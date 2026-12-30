# -*- coding: utf-8 -*-
"""P1 补充模型：ARIMA、ETS、LightGBM 在多滚动原点上的同口径对照。

与 p1_rolling 的差异：统计单变量模型不产生校准期批量预测，因此本脚本只做
原点 o 的 h=1/h=3 目标点预测与层级调和（权重用训练段一步拟合残差估计），
不重复计算保形区间。信息口径：参数仅用训练段 [6, o-12) 估计；校准段
[o-12, o) 的已实现值以 append(refit=False) 方式作为已知历史追加，再向前
预测 h 步，目标 o+h-1 的信息截止为 o-1，与监督模型 feat_h 平移一致。
"""
import argparse, json, time, warnings
import numpy as np
warnings.filterwarnings("ignore")

import p1_experiments as E
from p1_lib import dm_abs
from p1_rolling import feat_h, CAL, T0_H1

R, C, Y, S, N, L = E.R, E.C, E.Y, E.S, E.N, E.L
HMAX = 3


def stat_one(j, o, kind):
    """返回 (h1_pred, h3_pred, fitted[T0:tr_end])，单节点。"""
    tr_end = o - CAL
    y = Y[j, T0_H1:tr_end].astype(float)
    ext = Y[j, tr_end:o].astype(float)
    last = float(y[-1])
    fitted = None
    try:
        if kind == "ARIMA":
            from statsmodels.tsa.arima.model import ARIMA
            try:
                res = ARIMA(y, order=(1, 0, 1)).fit()
            except Exception:
                res = ARIMA(y, order=(0, 1, 1)).fit()
        else:
            from statsmodels.tsa.holtwinters import ExponentialSmoothing
            try:
                res = ExponentialSmoothing(
                    y, trend="add", damped_trend=True,
                    initialization_method="estimated").fit()
            except Exception:
                res = ExponentialSmoothing(
                    y, initialization_method="estimated").fit()
        fitted = np.asarray(res.fittedvalues, float)
        try:
            res2 = res.append(ext, refit=False)
        except Exception:
            res2 = res
        fc = np.asarray(res2.forecast(HMAX), float)
        p1 = float(fc[0]); p3 = float(fc[HMAX - 1])
    except Exception:
        p1 = p3 = last
    if fitted is None or len(fitted) != len(y):
        fitted = y.copy()
    return max(p1, 0.0), max(p3, 0.0), np.maximum(fitted, 0)


def lgbm_fit_predict(o, h):
    from sklearn.multioutput import MultiOutputRegressor
    from lightgbm import LGBMRegressor
    tr_end = o - CAL
    tr_t = np.arange(T0_H1 + h - 1, tr_end)
    Xtr = np.array([feat_h(t, h) for t in tr_t])
    ytr = Y[:, tr_t].T
    p = E.scale_fit(Xtr, ytr)
    m = MultiOutputRegressor(LGBMRegressor(
        n_estimators=120, learning_rate=0.05, num_leaves=15,
        min_child_samples=5, random_state=42, verbosity=-1, n_jobs=2))
    m.fit(E.scale_X(Xtr, p), E.scale_y(ytr, p))
    # 训练拟合（用于权重残差）
    Btr = E.inv_y(m.predict(E.scale_X(Xtr, p)), p)
    tgt = o + h - 1
    Xt = E.scale_X(np.array([feat_h(tgt, h)]), p)
    bp = E.inv_y(m.predict(Xt), p)[0]
    return np.maximum(Btr, 0), np.maximum(bp, 0)


def run_origin(o, h, kind):
    tr_end = o - CAL
    tgt = o + h - 1
    if tgt >= Y.shape[1] or (tr_end - T0_H1) < 48:
        return None
    if kind in ("ARIMA", "ETS"):
        Btr = np.zeros((tr_end - T0_H1, N))
        bp = np.zeros(N)
        for j in range(N):
            p1, p3, fit = stat_one(j, o, kind)
            Btr[:, j] = fit
            bp[j] = p1 if h == 1 else p3
        # 一步拟合值对应目标月 T0..tr_end-1；h 步权重残差对齐到 T0+h-1 起
        Btr = Btr[h - 1:]
    else:
        Btr, bp = lgbm_fit_predict(o, h)
    resid = Y[:, T0_H1 + h - 1:tr_end].T - Btr
    ok = np.isfinite(resid).all(1)
    Ws = E.weights_from_resid(resid[ok])
    out = {"Base": bp}
    out["BU"] = S @ bp[4:]
    for nm in ("OLS", "WLS", "MinT"):
        out[nm] = E.stable_reconcile(bp.reshape(N, 1), S, Ws[nm]).ravel()
    actual = Y[:, tgt]
    rec = {"o": int(o), "actual0": float(actual[0])}
    for meth, v in out.items():
        rec[f"ae_{meth}"] = float(abs(actual[0] - v[0]))
        rec[f"pe_{meth}"] = float(v[0])
    return rec


def summarize(recs, h):
    methods = ["Base", "BU", "OLS", "WLS", "MinT"]
    act = np.array([r["actual0"] for r in recs])
    out = {"n_origins": len(recs), "h": h}
    for meth in methods:
        ae = np.array([r[f"ae_{meth}"] for r in recs])
        d = {"wape": round(float(ae.sum() / np.abs(act).sum() * 100), 4)}
        if meth != "Base":
            eb = np.array([r["actual0"] - r["pe_Base"] for r in recs])
            em = np.array([r["actual0"] - r[f"pe_{meth}"] for r in recs])
            try:
                st, pv = dm_abs(eb, em, h=h)
                d["dm_vs_base"] = [round(float(st), 4), round(float(pv), 4)]
            except Exception:
                d["dm_vs_base"] = None
        out[meth] = d
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--freq", choices=["quarter", "month"], default="quarter")
    ap.add_argument("--models", default="ARIMA,ETS,LightGBM")
    ap.add_argument("--out", default="work_r10/p1_extra_quarter.json")
    args = ap.parse_args()
    origins = list(range(66, 106, 3)) if args.freq == "quarter" else list(range(66, 106))
    t0 = time.time()
    res = {"meta": {"freq": args.freq, "origins": origins, "cal": CAL},
           "h1": {}, "h3": {}}
    for h in (1, 3):
        for kind in args.models.split(","):
            recs = []
            for o in origins:
                r = run_origin(o, h, kind)
                if r:
                    recs.append(r)
            s = summarize(recs, h)
            s["records"] = recs
            res[f"h{h}"][kind] = s
            print(f"[{time.time()-t0:6.1f}s] {args.freq} h{h} {kind:8s} n={s['n_origins']} "
                  + " ".join(f"{m}={s[m]['wape']:.2f}" for m in
                             ("Base", "BU", "OLS", "WLS", "MinT")), flush=True)
    json.dump(res, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("SAVED", args.out, f"{time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
