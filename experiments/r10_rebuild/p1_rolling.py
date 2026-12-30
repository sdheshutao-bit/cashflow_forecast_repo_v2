# -*- coding: utf-8 -*-
"""P1 多滚动原点稳健性实验（第十轮外审增补）。

协议（与 P2 滚动评估对齐，但保留 P1 的层级调和与保形校准）：
- 数据 60 项目 x108 月，64 节点；特征仅用预测原点之前信息。
- 原点 o = 校准窗结束/预测起点；校准 12 月 [o-12,o)，训练目标月 [t0,o-12)，
  最小训练 48；h 步直接预测目标月 t=o+h-1，特征相对 h=1 再平移 h-1，
  不使用目标月前 1 期之外、对 h>1 尚不可得的合同/回款（避免前视）。
- 每原点估计 WLS/MinT 权重并对单点层级预测调和；用该原点前 12 个校准月
  的同 horizon 残差做 90% 保形区间。
- 季频原点 o=66,69,...,105（h=3 目标不重叠）；月频 o=66..105（h=3 相邻
  目标重叠 2 个月）。汇总 DM 用 HAC，截断 h-1 + Harvey 小样本修正；
  训练窗高度重叠导致的参数相关无法由 HAC 消除，仅作描述性稳健性。
"""
import argparse, json, time, warnings
import numpy as np
warnings.filterwarnings("ignore")

import p1_experiments as E
from p1_lib import dm_abs, conformal_q

R, C, Y, S, N, L = E.R, E.C, E.Y, E.S, E.N, E.L
CAL = 12
MINTR = 48
T0_H1 = L            # h=1 最早目标月索引 6


def feat_h(t, h):
    """目标月 t、步长 h 的直接特征：信息截止 t-h（含），与 h=1 特征同源。"""
    u = t - h + 1
    if u - L < 0:
        raise ValueError("特征历史不足")
    return np.concatenate([R[:, u - L:u].mean(1), C[:, u - 1], R[:, u - 1]])


def fit_learning(kind, h, tr_t):
    Xtr = np.array([feat_h(t, h) for t in tr_t])
    ytr = Y[:, tr_t].T
    p = E.scale_fit(Xtr, ytr)
    if kind == "MLP":
        from sklearn.neural_network import MLPRegressor
        mods = []
        for s in E.SEEDS:
            m = MLPRegressor(hidden_layer_sizes=(64, 32), activation="relu",
                             alpha=1.0, random_state=s, max_iter=3000)
            m.fit(E.scale_X(Xtr, p), E.scale_y(ytr, p))
            mods.append(m)
        def pred(ts):
            Xs = E.scale_X(np.array([feat_h(t, h) for t in ts]), p)
            return np.mean([E.inv_y(m.predict(Xs), p) for m in mods], 0)
        return pred
    m = E.make_model(kind)
    m.fit(E.scale_X(Xtr, p), E.scale_y(ytr, p))
    def pred(ts):
        Xs = E.scale_X(np.array([feat_h(t, h) for t in ts]), p)
        return E.inv_y(m.predict(Xs), p)
    return pred


def run_origin(o, h, kind):
    t0 = L + h - 1
    tr_t = np.arange(t0, o - CAL)
    cal_t = np.arange(o - CAL, o)
    tgt = o + h - 1
    if len(tr_t) < MINTR or tgt >= Y.shape[1]:
        return None
    if kind == "Naive":
        Btr = Y[:, tr_t - h].T
        Bcal = Y[:, cal_t - h].T
        bp = Y[:, tgt - h].copy()
    else:
        fpred = fit_learning(kind, h, tr_t)
        Btr = fpred(tr_t)
        Bcal = fpred(cal_t)
        bp = fpred([tgt])[0]
    Btr = np.maximum(Btr, 0)
    Bcal = np.maximum(Bcal, 0)
    bp = np.maximum(bp, 0)
    resid = Y[:, tr_t].T - Btr
    ok = np.isfinite(resid).all(1)
    Ws = E.weights_from_resid(resid[ok])

    def recon_vec(v):
        out = {"Base": v}
        out["BU"] = S @ v[4:]
        for nm in ("OLS", "WLS", "MinT"):
            out[nm] = E.stable_reconcile(v.reshape(N, 1), S, Ws[nm]).ravel()
        return out

    pred_m = recon_vec(bp)
    cal_m = recon_vec_cal(Bcal, S, Ws)
    actual = Y[:, tgt]
    rec = {"o": int(o), "tgt": int(tgt), "actual0": float(actual[0])}
    for meth, pv in pred_m.items():
        rec[f"ae_{meth}"] = float(abs(actual[0] - pv[0]))
        rec[f"pe_{meth}"] = float(pv[0])
    # 90% 保形（Base 与 MinT），校准残差同 horizon
    for meth in ("Base", "MinT"):
        cp = cal_m[meth]
        scores = np.abs(Y[0, cal_t] - cp[:, 0])
        q = conformal_q(scores, 0.10)
        pv = pred_m[meth][0]
        lo, hi = pv - q, pv + q
        rec[f"cov_{meth}"] = bool(lo <= actual[0] <= hi)
        rec[f"w_{meth}"] = float(2 * q)
    return rec


def recon_vec_cal(Bcal, S, Ws):
    out = {"Base": Bcal}
    out["BU"] = (S @ Bcal[:, 4:].T).T
    for nm in ("OLS", "WLS", "MinT"):
        out[nm] = E.stable_reconcile(Bcal.T, S, Ws[nm]).T
    return out


def summarize(records, h):
    methods = ["Base", "BU", "OLS", "WLS", "MinT"]
    out = {"n_origins": len(records), "h": h}
    act = np.array([r["actual0"] for r in records])
    for meth in methods:
        ae = np.array([r[f"ae_{meth}"] for r in records])
        pe = np.array([r[f"pe_{meth}"] for r in records])
        wape = float(ae.sum() / np.abs(act).sum() * 100)
        d = {"wape": round(wape, 4),
             "pred_sum": round(float(pe.sum()), 1),
             "actual_sum": round(float(act.sum()), 1)}
        if meth != "Base":
            e_base = np.array([r["actual0"] - r["pe_Base"] for r in records])
            e_m = np.array([r["actual0"] - r[f"pe_{meth}"] for r in records])
            try:
                stat, p = dm_abs(e_base, e_m, h=h)
                d["dm_vs_base"] = [round(float(stat), 4), round(float(p), 4)]
            except Exception as ex:
                d["dm_vs_base"] = None
        if meth in ("Base", "MinT"):
            d["cov90"] = round(float(np.mean([r[f"cov_{meth}"] for r in records])) * 100, 2)
            d["width90_mean"] = round(float(np.mean([r[f"w_{meth}"] for r in records])), 1)
        out[meth] = d
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--freq", choices=["quarter", "month"], default="quarter")
    ap.add_argument("--models", default="Naive,Ridge,HistGB,MLP")
    ap.add_argument("--out", default="work_r10/p1_rolling.json")
    ap.add_argument("--only-origin", type=int, default=None)
    args = ap.parse_args()

    if args.only_origin is not None:
        origins = [args.only_origin]
    elif args.freq == "quarter":
        origins = list(range(66, 106, 3))      # 66..105, 14 个
    else:
        origins = list(range(66, 106))         # 40 个
    models = args.models.split(",")
    t0 = time.time()
    result = {"meta": {"freq": args.freq, "origins": origins, "cal": CAL,
                       "min_train": MINTR, "seed": E.SEEDS},
              "h1": {}, "h3": {}}
    for h in (1, 3):
        for kind in models:
            recs = []
            for o in origins:
                r = run_origin(o, h, kind)
                if r is not None:
                    recs.append(r)
            summ = summarize(recs, h)
            result[f"h{h}"][kind] = summ
            result[f"h{h}"][kind]["records"] = recs
            print(f"[{time.time()-t0:6.1f}s] {args.freq} h{h} {kind:7s} n={summ['n_origins']} "
                  + " ".join(f"{m}={summ[m]['wape']:.2f}" for m in
                             ("Base", "BU", "OLS", "WLS", "MinT"))
                  + f" covB={summ['Base'].get('cov90')} covM={summ['MinT'].get('cov90')}",
                  flush=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    print("SAVED", args.out, f"{time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
