# -*- coding: utf-8 -*-
"""第十轮 P1 统一滚动/窗口/保形/调和实验（只产 JSON，不改 docx）。
协议：h=1 滞后特征（预测月 t 仅用 t-1 及更早），批量一步预测；调和权重取训练样本内残差（与 rebuild_b_full 一致）。
固定末段 test=90:108 用于与旧稿对照；训练窗/校准窗/覆盖率为敏感性网格。
种子：MLP 42-46；树/线性固定 42。所有数字实跑，负结果不写显著。
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
import sys, json, math, warnings, time
warnings.filterwarnings("ignore")
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from p1_lib import (load, feature_matrix, build_S, reconcile, wape, mae,
                    conformal_q, dm_abs, node_wape_by_level, max_coherence, L, LAM, EPS, SEEDS)
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import Ridge, Lasso, RidgeCV, LassoCV
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor

T0 = time.time()
BASE = "."
OUT = BASE + "/work_r10/p1_compare.json"
R, C, Y, groups, gmap, pids = load()
X = feature_matrix(R, C)          # 行 i <-> 目标月 t=L+i
S = build_S(gmap)
N = 64

def f2(x):
    return None if x is None else round(float(x), 4)

def scale_fit(Xtr, ytr):
    xmu, xsd = Xtr.mean(0), Xtr.std(0); xsd[xsd == 0] = 1
    ymu, ysd = ytr.mean(0), ytr.std(0); ysd[ysd == 0] = 1
    return xmu, xsd, ymu, ysd

def scale_X(X, p):
    xmu, xsd, ymu, ysd = p
    return (X - xmu) / xsd

def scale_y(y, p):
    xmu, xsd, ymu, ysd = p
    return (y - ymu) / ysd

def inv_y(yn, p):
    xmu, xsd, ymu, ysd = p
    return yn * ysd + ymu

def make_model(kind):
    if kind == "Ridge":
        # 训练内 GCV 选正则强度，避免高维小样本下发散（不使用测试信息）
        return RidgeCV(alphas=np.logspace(-2, 4, 13))
    if kind == "Lasso":
        return MultiOutputRegressor(
            LassoCV(n_alphas=40, cv=3, max_iter=8000, random_state=42), n_jobs=1)
    if kind == "RF":
        return MultiOutputRegressor(
            RandomForestRegressor(n_estimators=120, min_samples_leaf=2,
                                  random_state=42, n_jobs=2), n_jobs=1)
    if kind == "HistGB":
        return MultiOutputRegressor(
            HistGradientBoostingRegressor(max_iter=120, learning_rate=0.05,
                                           max_leaf_nodes=15, random_state=42), n_jobs=1)
    raise ValueError(kind)

def fit_predict_sklearn(kind, tr_end, cal_end, tr_start=L):
    """返回 Btr(n_tr×64), Bcal, Bte（原始量纲）。"""
    Xtr, ytr = X[tr_start-L:tr_end-L], Y[:, tr_start:tr_end].T
    p = scale_fit(Xtr, ytr)
    m = make_model(kind)
    m.fit(scale_X(Xtr, p), scale_y(ytr, p))
    def pred(a, b):
        if b <= a:
            return np.zeros((0, N))
        Xs = X[a-L:b-L]
        return inv_y(m.predict(scale_X(Xs, p)), p)
    return pred(tr_start, tr_end), pred(tr_end, cal_end), pred(cal_end, 108)

def fit_predict_mlp(tr_end, cal_end, tr_start=L, seeds=SEEDS):
    Xtr, ytr = X[tr_start-L:tr_end-L], Y[:, tr_start:tr_end].T
    p = scale_fit(Xtr, ytr)
    Xtr_n, ytr_n = scale_X(Xtr, p), scale_y(ytr, p)
    def seg(a, b):
        if b <= a:
            return np.zeros((0, N))
        Xs = scale_X(X[a-L:b-L], p)
        acc = []
        for s in seeds:
            mlp = MLPRegressor(hidden_layer_sizes=(64, 32), activation="relu",
                               alpha=1.0, random_state=s, max_iter=3000)
            mlp.fit(Xtr_n, ytr_n)
            acc.append(inv_y(mlp.predict(Xs), p))
        return np.mean(acc, 0)
    return seg(tr_start, tr_end), seg(tr_end, cal_end), seg(cal_end, 108)

def naive_pred(a, b, lag):
    ts = np.arange(a, b)
    idx = ts - lag
    ok = idx >= 0
    out = np.full((len(ts), N), np.nan)
    out[ok] = Y[:, idx[ok]].T
    return out

def mean_pred(tr_end, a, b):
    mu = Y[:, L:tr_end].mean(1)
    return np.tile(mu, (b-a, 1))

def weights_from_resid(resid):
    W_ols = np.eye(N)
    W_wls = np.diag(resid.var(0) + 1e-8)
    Sig = np.atleast_2d(np.cov(resid, rowvar=False))
    W_mint = LAM * np.diag(np.diag(Sig)) + (1-LAM) * Sig
    return {"OLS": W_ols, "WLS": W_wls, "MinT": W_mint}

def stable_reconcile(B, S, W, rcond=1e-10, reg=1e-10):
    """尺度无关的广义最小二乘调和。B: 64×n，返回 64×n。

    旧实现对 G=S'W^{-1}S 直接加绝对常数 1e-6·I；当项目层方差较大时
    G 的小特征值远小于该常数，正则项主导投影，会把准确的高层预测拉偏。
    这里 W 与 G 均用 pinv(rcond) 处理层级共线，仅追加按迹缩放的极小相对地板。
    """
    W = np.asarray(W, float)
    Wi = np.linalg.pinv(W, rcond=rcond)
    G = S.T @ Wi @ S
    scale = float(np.trace(G) / G.shape[0]) if np.trace(G) > 0 else 1.0
    G = G + reg * scale * np.eye(G.shape[0])
    P = np.linalg.pinv(G, rcond=rcond) @ S.T @ Wi
    return S @ P @ B


def apply_recon(B, S, Ws):
    """B: n×64。返回 {method: n×64}，含 Base/BU/OLS/WLS/MinT。"""
    out = {"Base": B}
    out["BU"] = (S @ B[:, 4:].T).T
    for name in ("OLS", "WLS", "MinT"):
        out[name] = stable_reconcile(B.T, S, Ws[name]).T
    return out

def weighted_quantile(vals, weights, q):
    vals = np.asarray(vals); weights = np.asarray(weights, float)
    o = np.argsort(vals); vals, weights = vals[o], weights[o]
    cw = np.cumsum(weights) / weights.sum()
    return float(vals[np.searchsorted(cw, q)])

def conformal_block(cal_p, cal_a, te_p, te_a, n_cal):
    """企业层保形，返回各 alpha/方法 的覆盖与宽度。cal_*: ncal×64（已调和某方法）。"""
    res = cal_a[:, 0] - cal_p[:, 0]
    out = {}
    for alpha in (0.20, 0.10, 0.05):
        k = math.ceil((n_cal + 1) * (1-alpha))
        reachable = k <= n_cal
        q = conformal_q(np.abs(res), alpha)
        lo = te_p[:, 0] - q; hi = te_p[:, 0] + q
        cov = float(np.mean((te_a[:, 0] >= lo) & (te_a[:, 0] <= hi)) * 100)
        w = float((hi-lo).mean())
        w0 = float(np.mean(hi - np.maximum(0, lo)))
        # 非对称经验分位（小样本，clamp）
        qlo = float(np.quantile(res, alpha/2)); qhi = float(np.quantile(res, 1-alpha/2))
        lo_a = te_p[:, 0] + qlo; hi_a = te_p[:, 0] + qhi
        cov_a = float(np.mean((te_a[:, 0] >= lo_a) & (te_a[:, 0] <= hi_a)) * 100)
        w_a = float((hi_a-lo_a).mean())
        # 近期加权（gamma 指数）
        gamma = 0.95
        wts = gamma ** np.arange(n_cal-1, -1, -1)
        qw = weighted_quantile(np.abs(res), wts, 1-alpha)
        lo_w = te_p[:, 0]-qw; hi_w = te_p[:, 0]+qw
        cov_w = float(np.mean((te_a[:,0]>=lo_w)&(te_a[:,0]<=hi_w))*100)
        out[f"alpha_{alpha:.2f}"] = dict(
            k=int(k), reachable=reachable, q=f2(q),
            cov=f2(cov), width=f2(w), width0=f2(w0),
            asym_cov=f2(cov_a), asym_width=f2(w_a),
            w_cov=f2(cov_w), w_width=f2((hi_w-lo_w).mean()))
    # 在线扩展（alpha=.10）：逐月把已实现测试残差加入
    q0 = conformal_q(np.abs(res), 0.10)
    online_res = list(np.abs(res)); cov=0; widths=[]
    for i in range(len(te_a)):
        q = np.sort(online_res)[min(len(online_res)-1,
                    math.ceil((len(online_res)+1)*0.9)-1)]
        lo = te_p[i,0]-q; hi=te_p[i,0]+q
        widths.append(2*q)
        if lo <= te_a[i,0] <= hi: cov += 1
        online_res.append(abs(te_a[i,0]-te_p[i,0]))
    out["online_a0.10"] = dict(cov=f2(cov/len(te_a)*100), width=f2(np.mean(widths)))
    return out

def run_fold(tr_end, cal_end, te_end=108, tr_start=L,
             kinds=("Naive","SN","Mean","Ridge","Lasso","RF","HistGB","MLP"),
             mlp_seeds=SEEDS, do_conformal=True):
    te_a = Y[:, cal_end:te_end].T
    cal_a = Y[:, tr_end:cal_end].T
    result = {"tr_start": tr_start, "tr_end": tr_end, "cal_end": cal_end,
              "n_train": tr_end-tr_start, "n_cal": cal_end-tr_end, "n_test": te_end-cal_end}
    for kind in kinds:
        try:
            if kind == "Naive":
                Btr = naive_pred(tr_start, tr_end, 1)
                Bcal = naive_pred(tr_end, cal_end, 1)
                Bte = naive_pred(cal_end, te_end, 1)
            elif kind == "SN":
                Btr = naive_pred(tr_start, tr_end, 12)
                Bcal = naive_pred(tr_end, cal_end, 12)
                Bte = naive_pred(cal_end, te_end, 12)
            elif kind == "Mean":
                mu = Y[:, tr_start:tr_end].mean(1)
                Btr = np.tile(mu, (tr_end-tr_start, 1))
                Bcal = np.tile(mu, (cal_end-tr_end, 1))
                Bte = np.tile(mu, (te_end-cal_end, 1))
            elif kind == "MLP":
                Btr, Bcal, Bte = fit_predict_mlp(tr_end, cal_end, tr_start, mlp_seeds)
            else:
                Btr, Bcal, Bte = fit_predict_sklearn(kind, tr_end, cal_end, tr_start)
            # 流入量非负：统一对基础预测截断（线性/MLP 小样本外推可能为负）；
            # 截断发生在调和前，线性调和仍保持层级可加（相干误差为0）。
            Btr = np.maximum(Btr, 0); Bcal = np.maximum(Bcal, 0); Bte = np.maximum(Bte, 0)
            resid = Y[:, tr_start:tr_end].T - Btr
            ok = np.isfinite(resid).all(1)   # 季节朴素在最早若干月无滞后值
            Ws = weights_from_resid(resid[ok])
            te_m = apply_recon(Bte, S, Ws)
            cal_m = apply_recon(Bcal, S, Ws)
            rows = {}
            for meth, P in te_m.items():
                ent, grp, proj = node_wape_by_level(te_a, P)
                rows[meth] = dict(ent=f2(ent), grp=f2(grp), proj=f2(proj),
                                  maxcoh=f2(max_coherence(P)))
            # DM：MinT/WLS vs Base（企业绝对误差，h=1）
            for cmp in ("WLS", "MinT"):
                try:
                    stat, p = dm_abs(te_a[:,0]-te_m["Base"][:,0],
                                     te_a[:,0]-te_m[cmp][:,0], h=1)
                    rows[cmp]["dm_vs_base"] = [f2(stat), f2(p)]
                except Exception:
                    pass
            if do_conformal:
                conf = {}
                for meth in ("Base", "WLS", "MinT"):
                    conf[meth] = conformal_block(cal_m[meth], cal_a, te_m[meth], te_a,
                                                cal_end-tr_end)
                rows["_conformal"] = conf
            # MLP 坍缩诊断
            if kind == "MLP":
                rows["_collapse"] = dict(
                    pred_mean=f2(te_m["Base"][:,0].mean()),
                    actual_mean=f2(te_a[:,0].mean()),
                    ratio=f2(te_m["Base"][:,0].mean()/te_a[:,0].mean()))
            result[kind] = rows
            print(f"  [{time.time()-T0:6.1f}s] fold {tr_end}/{cal_end} {kind:7s} "
                  f"Base ent={rows['Base']['ent']} MinT={rows['MinT']['ent']} "
                  f"coh={rows['MinT']['maxcoh']}", flush=True)
        except Exception as e:
            result[kind] = {"error": repr(e)}
            print("  ERROR", kind, repr(e), flush=True)
    return result

def main():
    out = {"meta": dict(protocol="h1 lag one-step; train residual weights; seed42/MLP42-46",
                        lam=LAM, note="统一滚动/窗口/保形实验；旧值仅作协议对照，不代表同口径"),
           "legacy_docx": {
               "baselines_h18_const": {"Naive": [62.92,33625.89,5.013],
                                        "SeasonalNaive": [60.48,32324.40,7.397],
                                        "Mean": [53.51,28600.22,4.264]},
               "mlp_main": {"Base":[72.69,72.72,76.95,324.71,77.8,135673.66],
                            "BU":[72.67,72.86,76.95,0.0,77.8,135612.16],
                            "OLS":[72.65,72.85,76.95,0.0,77.8,135665.97],
                            "WLS":[72.63,72.82,76.91,0.0,77.8,135650.40],
                            "MinT":[72.61,72.80,76.90,0.0,77.8,135657.43]}},
           "main_78_90": None, "train_windows": {}, "cal_windows": {}}

    print("=== 主折 train6:78 cal78:90 test90:108 ===", flush=True)
    out["main_78_90"] = run_fold(78, 90)
    json.dump(out, open(OUT, "w"), ensure_ascii=False, indent=1)

    rep = ("Ridge", "HistGB", "MLP")
    print("=== 训练窗 48/60/72（tr_end78,cal78:90,test90:108；代表模型） ===", flush=True)
    for win in (48, 60, 72):
        out["train_windows"][str(win)] = run_fold(
            78, 90, tr_start=78-win, kinds=rep, do_conformal=False)
        json.dump(out, open(OUT, "w"), ensure_ascii=False, indent=1)

    print("=== 校准窗 12/18/24（test90:108；训练自t6；代表模型+保形） ===", flush=True)
    for cal in (12, 18, 24):
        tr_end = 90-cal
        out["cal_windows"][str(cal)] = run_fold(
            tr_end, 90, kinds=rep, do_conformal=True)
        json.dump(out, open(OUT, "w"), ensure_ascii=False, indent=1)

    json.dump(out, open(OUT, "w"), ensure_ascii=False, indent=1)
    print("ALL DONE", OUT, f"{time.time()-T0:.0f}s", flush=True)

if __name__ == "__main__":
    main()
