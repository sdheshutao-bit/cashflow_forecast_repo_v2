# -*- coding: utf-8 -*-
"""第十一轮 P1 第二批：
E 移动块bootstrap + 块符号置换（基于 p1_month.json 逐原点绝对误差差）；
F 准入规则的无测试泄露代理：每原点仅用12个同horizon校准月在 BU/WLS/MinT 中选方法；
G 主折多元线性回归、XGBoost 同口径对照。
全部固定种子；小样本/重叠下不制造显著。
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import sys, json, time, warnings
warnings.filterwarnings("ignore")
import numpy as np

BASE = "."
R10 = BASE + "/work_r10"
sys.path.insert(0, R10)
import p1_experiments as E  # noqa
import p1_rolling as R      # noqa
from p1_lib import node_wape_by_level  # noqa

T0 = time.time()
OUT = BASE + "/work_r11/p1_r11_more.json"
rng = np.random.default_rng(20261230)
month = json.load(open(R10 + "/p1_month.json"))
Y, X, S, L, N = E.Y, E.X, E.S, E.L, E.N
res = {"block": {}, "selection": {}, "extra_models": {}}

def log(*a): print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)

# ---------- E block bootstrap / 块符号置换 ----------
def mbb_ci(d, b, B=10000):
    n = len(d)
    nb = int(np.ceil(n / b))
    idx_start = rng.integers(0, n, size=(B, nb))
    means = np.empty(B)
    for k in range(B):
        inds = []
        for s in idx_start[k]:
            inds.extend((s + np.arange(b)) % n)
        means[k] = d[np.array(inds[:n])].mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    # 块符号置换（按块整体翻号）
    nblk = int(np.ceil(n / b))
    obs = d.mean()
    cnt = 0
    perm_means = np.empty(20000)
    for k in range(20000):
        signs = rng.choice([-1.0, 1.0], size=nblk)
        sd = d.copy()
        for j in range(nblk):
            sd[j*b:(j+1)*b] *= signs[j]
        perm_means[k] = sd.mean()
    p = (1 + np.sum(np.abs(perm_means) >= abs(obs) - 1e-12)) / (20000 + 1)
    return {"block": b, "mean_ae_diff": round(float(obs), 2),
            "ci95": [round(float(lo), 2), round(float(hi), 2)],
            "block_sign_p": round(float(p), 4)}

for h in ("h1", "h3"):
    for m in ("Naive", "Ridge", "HistGB", "MLP"):
        try:
            recs = month[h][m]["records"]
        except KeyError:
            continue
        act = np.array([r["actual0"] for r in recs])
        eb = np.array([r["ae_Base"] for r in recs])
        em = np.array([r["ae_MinT"] for r in recs])
        d = eb - em  # >0 MinT 更省绝对误差
        wape_pp = float(d.sum() / act.sum() * 100)
        rows = []
        for b in ({1, 3} if h == "h1" else {1, 3, 6}):
            rows.append(mbb_ci(d, b))
        res["block"][f"{h}_{m}"] = {
            "n": len(recs), "wape_diff_pp_Base_minus_MinT": round(wape_pp, 3),
            "blocks": rows}
        log("block", h, m, "pp", round(wape_pp, 2),
            [(x["block"], x["ci95"], x["block_sign_p"]) for x in rows])
json.dump(res, open(OUT, "w"), ensure_ascii=False, indent=1)

# ---------- F 校准段方法选择（准入规则代理，Ridge/Hist，月频） ----------
def cal_wape(cal_a0, pred0):
    return float(np.abs(cal_a0 - pred0).sum() / np.abs(cal_a0).sum() * 100)

for h in (1, 3):
    for kind in ("Ridge", "HistGB"):
        origins = list(range(66, 106))
        chosen_ae = []; fixed = {k: [] for k in ("BU", "WLS", "MinT")}
        picks = {"BU": 0, "WLS": 0, "MinT": 0}
        act_sum = 0.0
        for o in origins:
            t0 = R.L + h - 1
            tr_t = np.arange(t0, o - R.CAL)
            cal_t = np.arange(o - R.CAL, o)
            tgt = o + h - 1
            if len(tr_t) < R.MINTR or tgt >= Y.shape[1]:
                continue
            fpred = R.fit_learning(kind, h, tr_t)
            Btr = np.maximum(fpred(tr_t), 0)
            Bcal = np.maximum(fpred(cal_t), 0)
            bp = np.maximum(fpred([tgt])[0], 0)
            resid = Y[:, tr_t].T - Btr
            ok = np.isfinite(resid).all(1)
            Ws = E.weights_from_resid(resid[ok])
            cal_m = R.recon_vec_cal(Bcal, R.S, Ws)
            scores = {meth: cal_wape(Y[0, cal_t], cal_m[meth][:, 0])
                      for meth in ("BU", "WLS", "MinT")}
            star = min(scores, key=scores.get)
            picks[star] += 1
            # 单点调和
            def rv(v):
                out = {"BU": R.S @ v[4:]}
                for nm in ("WLS", "MinT"):
                    out[nm] = E.stable_reconcile(v.reshape(R.N, 1), R.S, Ws[nm]).ravel()
                return out
            pv = rv(bp)
            actual0 = Y[0, tgt]
            chosen_ae.append(abs(actual0 - pv[star][0]))
            for k in fixed:
                fixed[k].append(abs(actual0 - pv[k][0]))
            act_sum += abs(actual0)
        sel = {"n": len(chosen_ae),
               "selected_WAPE": round(float(np.sum(chosen_ae) / act_sum * 100), 3),
               "pick_freq": picks}
        for k in fixed:
            sel[f"{k}_WAPE"] = round(float(np.sum(fixed[k]) / act_sum * 100), 3)
        res["selection"][f"h{h}_{kind}"] = sel
        log("select", h, kind, sel)
json.dump(res, open(OUT, "w"), ensure_ascii=False, indent=1)

# ---------- G 多元线性 / XGBoost 主折 ----------
from sklearn.linear_model import LinearRegression
from sklearn.multioutput import MultiOutputRegressor
from xgboost import XGBRegressor

Y, X, S, L = E.Y, E.X, E.S, E.L
TR_S, TR_E, CAL_E, TE_E = L, 78, 90, 108
te_a = Y[:, CAL_E:TE_E].T

def run_extra(kind):
    Xtr, ytr = X[0:TR_E-L], Y[:, TR_S:TR_E].T
    p = E.scale_fit(Xtr, ytr)
    if kind == "Linear":
        m = MultiOutputRegressor(LinearRegression(), n_jobs=1)
    else:
        m = MultiOutputRegressor(
            XGBRegressor(n_estimators=120, max_depth=3, learning_rate=0.05,
                         subsample=0.8, colsample_bytree=0.6,
                         random_state=42, n_jobs=2, verbosity=0), n_jobs=1)
    m.fit(E.scale_X(Xtr, p), E.scale_y(ytr, p))
    def pred(a, b):
        return E.inv_y(m.predict(E.scale_X(X[a-L:b-L], p)), p)
    Btr = np.maximum(pred(TR_S, TR_E), 0)
    Bte = np.maximum(pred(CAL_E, TE_E), 0)
    resid = Y[:, TR_S:TR_E].T - Btr
    Ws = E.weights_from_resid(resid)
    te_m = E.apply_recon(Bte, S, Ws)
    row = {}
    for meth, P in te_m.items():
        e, g, pr = node_wape_by_level(te_a, P)
        row[meth] = {"ent": round(e, 3), "grp": round(g, 3), "proj": round(pr, 3)}
    return row

for kind in ("Linear", "XGBoost"):
    try:
        res["extra_models"][kind] = run_extra(kind)
        log("extra", kind, res["extra_models"][kind])
    except Exception as ex:
        res["extra_models"][kind] = {"error": repr(ex)}
        log("extra ERROR", kind, repr(ex))
json.dump(res, open(OUT, "w"), ensure_ascii=False, indent=1)
log("ALL DONE", OUT)
