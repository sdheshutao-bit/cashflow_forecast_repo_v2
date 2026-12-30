# -*- coding: utf-8 -*-
"""第十一轮 P1 增补（仅真实面板、固定种子、只产 JSON）：
A λ 收缩敏感性 + BU/WLS；B 两层/三层/两群粒度消融；
C 方向一致率与极端误差；D MLP 目标变换(log/均值/z)与校准偏置校正消融。
复用 work_r10 已验证的数据、S、稳定调和与 WAPE 口径。
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
import sys, json, time, math
import numpy as np

R10 = "./work_r10"
sys.path.insert(0, R10)
import p1_experiments as Q  # noqa: E402  导入即加载数据/X/S
from p1_lib import node_wape_by_level, max_coherence  # noqa: E402
from sklearn.neural_network import MLPRegressor  # noqa: E402

T0 = time.time()
OUT = "./work_r11/p1_r11_core.json"
Y, X, S3, L = Q.Y, Q.X, Q.S, Q.L
TR_S, TR_E, CAL_E, TE_E = L, 78, 90, 108
te_a = Y[:, CAL_E:TE_E].T
cal_a = Y[:, TR_E:CAL_E].T
N = 64

def f2(x):
    return None if x is None or not np.isfinite(x) else round(float(x), 3)

def levels(actual, pred):
    e, g, p = node_wape_by_level(actual, pred)
    return {"ent": f2(e), "grp": f2(g), "proj": f2(p), "coh": f2(max_coherence(pred))}

def mint_W(resid, lam):
    Sig = np.atleast_2d(np.cov(resid, rowvar=False))
    D = np.diag(np.diag(Sig))
    return lam * D + (1 - lam) * Sig

def recon(B, S, W):
    return Q.stable_reconcile(B.T, S, W).T

def log(*a):
    print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)

result = {"meta": {"tr": [TR_S, TR_E], "cal": [TR_E, CAL_E], "te": [CAL_E, TE_E],
                   "note": "r11 lambda/granularity/direction/mlp-ablation; seed42-46"},
          "lambda_scan": {}, "granularity": {}, "direction": {}, "mlp_ablation": {}}

# ---------- 预计算 Ridge/Hist/MLP 主折预测与训练残差 ----------
cache = {}
for kind in ("Ridge", "HistGB", "MLP"):
    if kind == "MLP":
        Btr, Bcal, Bte = Q.fit_predict_mlp(TR_E, CAL_E, TR_S)
    else:
        Btr, Bcal, Bte = Q.fit_predict_sklearn(kind, TR_E, CAL_E, TR_S)
    Btr = np.maximum(Btr, 0); Bcal = np.maximum(Bcal, 0); Bte = np.maximum(Bte, 0)
    resid = Y[:, TR_S:TR_E].T - Btr
    ok = np.isfinite(resid).all(1)
    cache[kind] = dict(Btr=Btr, Bcal=Bcal, Bte=Bte, resid=resid[ok])
    log("cached", kind, "Base ent", levels(te_a, Bte)["ent"])

# ---------- A λ 扫描 ----------
for kind, d in cache.items():
    row = {}
    Wls = Q.weights_from_resid(d["resid"])
    row["BU"] = levels(te_a, Q.apply_recon(d["Bte"], S3, Wls)["BU"])
    row["WLS"] = levels(te_a, recon(d["Bte"], S3, Wls["WLS"]))
    for lam in (0.1, 0.3, 0.5, 0.7, 1.0):
        W = mint_W(d["resid"], lam)
        row[f"lam_{lam}"] = levels(te_a, recon(d["Bte"], S3, W))
    result["lambda_scan"][kind] = row
    log("lambda", kind, {k: v["ent"] for k, v in row.items()})
json.dump(result, open(OUT, "w"), ensure_ascii=False, indent=1)

# ---------- B 粒度消融 ----------
# 节点行：0=企业, 1=华东,2=华南,3=海外, 4:64=叶子；华东叶子0:20,华南20:40,海外40:60
def gran_S(kind_struct):
    leaf = S3[4:64, :]  # 60×60 单位
    if kind_struct == "two_layer":  # 企业+60叶子
        top = S3[0:1, :]
        S = np.vstack([top, leaf])
        top_idx = [0]
        return S, top_idx
    if kind_struct == "two_group":  # 企业+国内(华东+华南)+海外+叶子
        ent = S3[0:1, :]
        dom = (S3[1] + S3[2]).reshape(1, -1)
        ovs = S3[3:4, :]
        S = np.vstack([ent, dom, ovs, leaf])
        return S, [0, 1, 2]
    return S3, [0, 1, 2, 3]  # three_layer

for kind, d in cache.items():
    resid = d["resid"]; Bte = d["Bte"]
    gres = {}
    for struct in ("two_layer", "two_group", "three_layer"):
        S, top_idx = gran_S(struct)
        # 对应节点的基础预测与残差
        if struct == "two_layer":
            Btop = Bte[:, [0]]
            rtop = resid[:, [0]]
        elif struct == "two_group":
            Btop = np.column_stack([Bte[:, 0], Bte[:, 1] + Bte[:, 2], Bte[:, 3]])
            rtop = np.column_stack([resid[:, 0],
                                    resid[:, 1] + resid[:, 2], resid[:, 3]])
        else:
            Btop = Bte[:, 0:4]
            rtop = resid[:, 0:4]
        Bg = np.column_stack([Btop, Bte[:, 4:64]])
        rg = np.column_stack([rtop, resid[:, 4:64]])
        W = mint_W(rg, 0.3)
        base = levels(te_a[:, :Bg.shape[1]], Bg) if struct == "three_layer" else None
        rec = recon(Bg, S, W)
        # 顶层企业 WAPE 与相干（企业是第0行）
        ent_actual = te_a[:, 0]
        ent_pred = rec[:, 0]
        ent_wape = float(np.abs(ent_actual - ent_pred).sum() / ent_actual.sum() * 100)
        coh = max_coherence_full = None
        # 相干：企业 vs 叶子加总
        leaf_sum = rec[:, -60:].sum(1)
        coh_err = float(np.max(np.abs(rec[:, 0] - leaf_sum)))
        result["granularity"].setdefault(kind, {})[struct] = {
            "ent": f2(ent_wape), "top_leaf_gap": f2(coh_err),
            "n_nodes": Bg.shape[1]}
    log("granularity", kind, result["granularity"][kind])
json.dump(result, open(OUT, "w"), ensure_ascii=False, indent=1)

# ---------- C 方向一致率与极端误差（企业层，主折） ----------
prev = np.r_[Y[0, CAL_E - 1], te_a[:-1, 0]]
dy = te_a[:, 0] - prev
for kind, d in cache.items():
    Wls = Q.weights_from_resid(d["resid"])
    methods = Q.apply_recon(d["Bte"], S3, Wls)
    row = {}
    for meth in ("Base", "BU", "WLS", "MinT"):
        P = methods[meth][:, 0]
        dp = P - prev
        m = np.abs(dy) > 1e-9
        da = float(np.mean(np.sign(dy[m]) == np.sign(dp[m])) * 100)
        ae = np.abs(te_a[:, 0] - P)
        row[meth] = {"dir_acc": f2(da), "MAE": f2(ae.mean()),
                     "MaxAE": f2(ae.max()),
                     "MaxAE_month": int(CAL_E + int(np.argmax(ae)))}
    result["direction"][kind] = row
    log("direction", kind, row)
json.dump(result, open(OUT, "w"), ensure_ascii=False, indent=1)

# ---------- D MLP 目标变换 + 校准偏置校正 ----------
Xtr, ytr = X[0:TR_E - L], Y[:, TR_S:TR_E].T
Xcal, Xte = X[TR_E - L:CAL_E - L], X[CAL_E - L:TE_E - L]

def mlp_fit_predict(mode, seeds=(42, 43, 44, 45, 46)):
    def tf(y):
        if mode == "z":
            mu, sd = y.mean(0), y.std(0); sd[sd == 0] = 1
            return (y - mu) / sd, ("z", mu, sd)
        if mode == "log":
            return np.log1p(np.maximum(y, 0)), ("log", None, None)
        if mode == "mean":
            mu = y.mean(0); mu_safe = np.where(mu < 1e-6, 1.0, mu)
            return y / mu_safe, ("mean", mu_safe, None)
    def itf(z, par):
        kind, a, b = par
        if kind == "z":
            return z * b + a
        if kind == "log":
            return np.expm1(z)
        return z * a
    # 特征 z-score
    xmu, xsd = Xtr.mean(0), Xtr.std(0); xsd[xsd == 0] = 1
    Xn = (Xtr - xmu) / xsd
    yt, par = tf(ytr)
    def run(Xs):
        Xsn = (Xs - xmu) / xsd
        acc = []
        for s in seeds:
            m = MLPRegressor(hidden_layer_sizes=(64, 32), activation="relu",
                             alpha=1.0, random_state=s, max_iter=3000)
            m.fit(Xn, yt)
            acc.append(itf(m.predict(Xsn), par))
        return np.maximum(np.mean(acc, 0), 0)
    return run(Xcal), run(Xte)

for mode in ("z", "log", "mean"):
    Bcal0, Bte0 = mlp_fit_predict(mode)
    # 训练残差用校准前预测近似：权重需训练残差；这里用校准残差估 W（小样本），
    # 为与主口径一致，偏置校正只改预测，调和 W 复用缓存 MLP 训练 W。
    d = cache["MLP"]
    Wls = Q.weights_from_resid(d["resid"])
    # 未校正
    base = levels(te_a, Bte0)
    rec0 = Q.apply_recon(Bte0, S3, Wls)
    mint0 = levels(te_a, rec0["MinT"])
    # 校准平均偏置（企业+全节点），加回测试预测（仅用校准段，无测试泄露）
    bias = (cal_a - Bcal0).mean(0)
    Bte_b = np.maximum(Bte0 + bias, 0)
    recb = Q.apply_recon(Bte_b, S3, Wls)
    base_b = levels(te_a, Bte_b)
    mint_b = levels(te_a, recb["MinT"])
    pm = float(Bte0[:, 0].mean()); pmb = float(Bte_b[:, 0].mean())
    am = float(te_a[:, 0].mean())
    result["mlp_ablation"][mode] = {
        "Base": base, "MinT": mint0,
        "pred_mean": f2(pm), "actual_mean": f2(am), "ratio": f2(pm / am),
        "bias": f2(bias[0]),
        "Base_biasCorr": base_b, "MinT_biasCorr": mint_b,
        "pred_mean_bc": f2(pmb), "ratio_bc": f2(pmb / am)}
    log("mlp_ablation", mode, result["mlp_ablation"][mode])
json.dump(result, open(OUT, "w"), ensure_ascii=False, indent=1)
log("ALL DONE", OUT)
