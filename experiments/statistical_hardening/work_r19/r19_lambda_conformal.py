# -*- coding: utf-8 -*-
"""r19 第二批：lambda(MinT收缩)扫描 + 分层WAPE + 同WLS权重滚动保形对比。

数据/口径全部复用 work_r10/p1_experiments.py（E）与 p1_rolling.py（PR）：
- 60项目x108月、64节点、L=6、特征仅用 t-1 及更早；流入预测非负截断在调和前。
- 主折固定切分 train 6:78 / cal 78:90 / test 90:108（与论文表5/表6、
  p1_final_scalars.json 完全同源），用于 lambda 扫描与分层 WAPE，并断言复现。
- 滚动保形为多原点样本外校准：每原点 o 仅用 [o-w, o) 校准残差（模型训练截止
  o-w），目标月 tgt=o+h-1；为公平比较窗长，12/18/24 主表取“共同可用原点”。

方法学标注（随结果引用）：
- lambda 是 MinT 协方差收缩 W=lambda*diag(diag Sigma)+(1-lambda)*Sigma；
  lambda=1 退化为对角 WLS（与 WLS 仅 1e-8 方差地板差异），BU/OLS 另列。
- 非对称区间用 Bonferroni 双侧单侧次序统计量（保守、短窗常“不可达”），
  不是完整条件分位 CQR；加权(γ)经验分位不具严格分布无关覆盖保证。
- 95% 在 n_cal<19 时有限样本阶数不足（reachable=False），区间退化为极端残差，
  不能宣称 95% 覆盖保证。
- h=3 相邻滚动目标重叠，原点误差相关，汇总覆盖仅描述性。
输出 work_r19/lambda_levels.json 与 conformal_rolling.json。
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
import sys, json, math, warnings
import numpy as np
warnings.filterwarnings("ignore")

BASE = "${CASHFLOW_ROOT}"
sys.path.insert(0, BASE + "/work_r10")
import p1_experiments as E  # noqa
import p1_rolling as PR    # noqa

R, C, Y, S = E.R, E.C, E.Y, E.S
N = E.N
L = E.L
LAMS = [0.1, 0.3, 0.5, 0.7, 1.0]
GAMMA = 0.95
ALPHAS = {80: 0.20, 90: 0.10, 95: 0.05}


def f3(x):
    return None if x is None or not np.isfinite(x) else round(float(x), 3)


# ----------------------------------------------------------------------
# 1) 主折：lambda 扫描 + 分层 WAPE（Ridge 与 MLP）
# ----------------------------------------------------------------------
def lambda_and_levels(model="Ridge"):
    tr_end, cal_end, te_end, tr_start = 78, 90, 108, 6
    if model == "MLP":
        Btr, Bcal, Bte = E.fit_predict_mlp(tr_end, cal_end, tr_start)
    else:
        Btr, Bcal, Bte = E.fit_predict_sklearn(model, tr_end, cal_end, tr_start)
    Btr = np.maximum(Btr, 0); Bte = np.maximum(Bte, 0)
    te_a = Y[:, cal_end:te_end].T
    resid = Y[:, tr_start:tr_end].T - Btr
    ok = np.isfinite(resid).all(1)
    resid = resid[ok]
    Sig = np.atleast_2d(np.cov(resid, rowvar=False))
    diagS = np.diag(np.diag(Sig))
    W_wls = np.diag(resid.var(0) + 1e-8)

    out = {"model": model, "n_train": int(tr_end - tr_start),
           "n_test": int(te_end - cal_end), "lambda_grid": LAMS,
           "methods": {}}

    def levels(P):
        ent, grp, proj = E.node_wape_by_level(te_a, P)
        return {"ent": f3(ent), "grp": f3(grp), "proj": f3(proj),
                "maxcoh": f3(E.max_coherence(P))}

    # Base / BU / OLS / WLS
    out["methods"]["Base"] = levels(Bte)
    out["methods"]["BU"] = levels((S @ Bte[:, 4:].T).T)
    out["methods"]["OLS"] = levels(
        E.stable_reconcile(Bte.T, S, np.eye(N)).T)
    P_wls = E.stable_reconcile(Bte.T, S, W_wls).T
    out["methods"]["WLS"] = levels(P_wls)
    # MinT 随 lambda
    for lam in LAMS:
        Wm = lam * diagS + (1 - lam) * Sig
        P = E.stable_reconcile(Bte.T, S, Wm).T
        out["methods"][f"MinT_lam{lam}"] = levels(P)
    # 复现校验：lambda=.3 应等于 E.weights_from_resid 的 MinT
    Ws = E.weights_from_resid(resid)
    P_ref = E.stable_reconcile(Bte.T, S, Ws["MinT"]).T
    ref_ent = f3(E.node_wape_by_level(te_a, P_ref)[0])
    out["check_lam03_mint_ent"] = ref_ent
    out["check_lam03_match"] = bool(
        abs(ref_ent - out["methods"]["MinT_lam0.3"]["ent"]) < 0.05)
    out["paper_reference"] = (
        "Ridge WLS ent=70.447/grp=70.547/proj=74.018; "
        "MLP WLS ent=71.926/grp=72.119/proj=76.173, MinT(.3)=71.884"
        if model in ("Ridge", "MLP") else "")
    print(f"[lambda/{model}] " + " ".join(
        f"{k}={v['ent']}" for k, v in out["methods"].items()
        if isinstance(v, dict) and "ent" in v))
    print(f"   check lam=.3 match={out['check_lam03_match']} "
          f"ent={ref_ent}")
    return out


# ----------------------------------------------------------------------
# 2) 滚动多原点：同 WLS 点预测/权重，多校准策略区间
# ----------------------------------------------------------------------
def finite_sym_q(absr, alpha):
    n = len(absr)
    k = min(max(math.ceil((n + 1) * (1 - alpha)), 1), n)
    reachable = math.ceil((n + 1) * (1 - alpha)) <= n
    return float(np.sort(absr)[k - 1]), reachable, k


def asym_bounds(r, alpha):
    """Bonferroni 双侧单侧次序统计量。返回 (lo_q,hi_q,reachable_lo,hi,klo,khi)。"""
    n = len(r)
    rs = np.sort(r)
    khi_raw = math.ceil((n + 1) * (1 - alpha / 2))
    klo_raw = math.floor((n + 1) * (alpha / 2))
    khi = min(max(khi_raw, 1), n)
    klo = min(max(klo_raw, 1), n)
    reachable = (khi_raw <= n) and (klo_raw >= 1 and klo_raw <= n)
    # 下界分位取小序统计、上界取大序统计；r=y-p
    return float(rs[klo - 1]), float(rs[khi - 1]), reachable, klo, khi


def weighted_sym_q(absr, n, alpha, gamma=GAMMA):
    wts = gamma ** np.arange(n - 1, -1, -1)  # 越近权重越大（残差按时间升序）
    return E.weighted_quantile(absr, wts, 1 - alpha)


def eval_intervals(records, method="sym"):
    """records: list of dict(p, actual, resid_cal(list), n_cal, reachable info)
    汇总池化覆盖、平均宽度、零截断宽度与截断后覆盖。"""
    rows = {lv: {"cov": [], "width": [], "width0": [], "cov0": [],
                 "reachable_all": True} for lv in ALPHAS}
    for rec in records:
        p, a = rec["p"], rec["actual"]
        r = np.asarray(rec["resid"])
        n = len(r)
        for lv, alpha in ALPHAS.items():
            if method == "sym":
                q, reach, _ = finite_sym_q(np.abs(r), alpha)
                lo, hi = p - q, p + q
            elif method == "ewm":
                q = weighted_sym_q(np.abs(r), n, alpha)
                reach = True  # 加权无有限样本交换性保证，不标可达
                lo, hi = p - q, p + q
            elif method == "asym":
                qlo, qhi, reach, _, _ = asym_bounds(r, alpha)
                lo, hi = p + qlo, p + qhi
            lo0 = max(lo, 0.0)
            cov = bool(lo <= a <= hi)
            cov0 = bool(lo0 <= a <= hi)
            rows[lv]["cov"].append(cov)
            rows[lv]["cov0"].append(cov0)
            rows[lv]["width"].append(hi - lo)
            rows[lv]["width0"].append(hi - lo0)
            rows[lv]["reachable_all"] &= bool(reach)
    summary = {}
    for lv, d in rows.items():
        summary[f"{lv}"] = {
            "coverage_pct": f3(100 * np.mean(d["cov"])),
            "coverage_after_trunc_pct": f3(100 * np.mean(d["cov0"])),
            "mean_width": f3(np.mean(d["width"])),
            "mean_width_nonneg": f3(np.mean(d["width0"])),
            "n_origins": len(records),
            "finite_sample_reachable": d["reachable_all"],
        }
    return summary


def rolling_conformal(h=1, model="Ridge"):
    t0 = L + h - 1
    # 共同原点：满足最长窗 w=24 训练>=48 且目标不越界
    origins = list(range(66, 106))
    common = []
    for o in origins:
        if o + h - 1 >= Y.shape[1]:
            continue
        if (o - 24) - t0 >= 48:
            common.append(o)
    out = {"h": h, "model": model, "windows": [12, 18, 24],
           "common_origins": common, "n_common": len(common),
           "gamma": GAMMA, "by_window": {}}
    for w in (12, 18, 24):
        recs = []
        used = []
        for o in common:
            tr_t = np.arange(t0, o - w)
            cal_t = np.arange(o - w, o)
            tgt = o + h - 1
            if len(tr_t) < 48:
                continue
            pred = PR.fit_learning(model, h, tr_t)
            Btr = np.maximum(pred(tr_t), 0)
            Bcal = np.maximum(pred(cal_t), 0)
            bp = np.maximum(pred([tgt])[0], 0)
            resid_tr = Y[:, tr_t].T - Btr
            ok = np.isfinite(resid_tr).all(1)
            Ws = E.weights_from_resid(resid_tr[ok])
            W = Ws["WLS"]
            cal_w = E.stable_reconcile(Bcal.T, S, W).T
            p_w = E.stable_reconcile(bp.reshape(N, 1), S, W).ravel()
            cal_resid = (Y[0, cal_t] - cal_w[:, 0])
            recs.append({"p": float(p_w[0]), "actual": float(Y[0, tgt]),
                         "resid": cal_resid.tolist(), "n_cal": w})
            used.append(o)
        win_out = {"n_origins": len(recs), "origins": used,
                   "symmetric": eval_intervals(recs, "sym"),
                   "asymmetric_bonferroni": eval_intervals(recs, "asym"),
                   "ewm_gamma095": eval_intervals(recs, "ewm")}
        # 均值漂移：校准期 vs 目标期实际企业流入
        cal_mean = np.mean([np.mean(r["resid"]) for r in recs])  # 平均有向残差
        act = np.array([r["actual"] for r in recs])
        pp = np.array([r["p"] for r in recs])
        win_out["diagnostics"] = {
            "mean_actual": f3(act.mean()),
            "mean_pred_wls": f3(pp.mean()),
            "mean_signed_cal_resid": f3(cal_mean),
            "wape_wls_pct": f3(np.abs(act - pp).sum() / np.abs(act).sum() * 100)}
        out["by_window"][str(w)] = win_out
        print(f"[conf h{h} w{w}] n={len(recs)} WAPE="
              f"{win_out['diagnostics']['wape_wls_pct']} "
              f"sym90 cov/width/width0="
              f"{win_out['symmetric']['90']['coverage_pct']}/"
              f"{win_out['symmetric']['90']['mean_width']}/"
              f"{win_out['symmetric']['90']['mean_width_nonneg']} "
              f"asym90={win_out['asymmetric_bonferroni']['90']['coverage_pct']}/"
              f"{win_out['asymmetric_bonferroni']['90']['mean_width_nonneg']} "
              f"ewm90={win_out['ewm_gamma095']['90']['coverage_pct']}/"
              f"{win_out['ewm_gamma095']['90']['mean_width_nonneg']}")
    return out


def main():
    lam = {}
    for mdl in ("Ridge", "MLP"):
        try:
            lam[mdl] = lambda_and_levels(mdl)
        except Exception as ex:
            import traceback; traceback.print_exc()
            lam[mdl] = {"error": repr(ex)}
    json.dump(lam, open(BASE + "/work_r19/lambda_levels.json", "w"),
              ensure_ascii=False, indent=1)

    conf = {}
    for h in (1, 3):
        try:
            conf[f"h{h}"] = rolling_conformal(h, "Ridge")
        except Exception:
            import traceback; traceback.print_exc()
            conf[f"h{h}"] = {"error": "failed"}
    json.dump(conf, open(BASE + "/work_r19/conformal_rolling.json", "w"),
              ensure_ascii=False, indent=1)
    print("SAVED lambda_levels.json / conformal_rolling.json")


if __name__ == "__main__":
    main()
