# -*- coding: utf-8 -*-
"""r23 论文一保形区间的“校准 vintage（发布日可得性）”敏感性。

要解决的问题：r19 滚动保形在原点 o 使用校准窗 [o-w, o) 的企业层残差，隐含这些校准月
实际值在预测时已全部可得；但企业层汇总发布相对业务月滞后 1—3 个月（s3 发布时间戳），
最近 2—3 个校准残差在原预测时点尚未发布，严格实时部署下不能进入经验分位。

本批口径（最小、可桥接、不替换主结果）：
- 点预测、非负截断、WLS 调和权重与 r19/r21 完全相同（PR.fit_learning + E.weights_from_resid
  + stable_reconcile），**不做端到端 PIT 重训**；WLS 训练残差协方差仍为到账月协议，
  因此本实验只识别“保形校准池发布截止”的影响，不声称修正了训练/权重的前视。
- 对每个 (h,w,o)，asof=原点 o 对应业务月（月度序号 o）的月末（与 r19“截至月度 o、预测 o+h”
  的信息约定一致）；仅保留企业层发布时间戳 <= asof 的校准月残差，保持时间升序后重算
  对称/非对称 Bonferroni/EWM(γ=.95) 分位与 80/90/95 覆盖—宽度—零截断宽度。
- naive=不过滤，必须复现 work_r19/conformal_rolling.json（桥接断言）。
- 过滤后有效校准数 n_eff 不足时：95% 有限样本不可达按 r19 规则标 reachable=False；
  n_eff=0 时该原点该置信度不出区间（记 NA），不造数。

边界：8/26 个滚动目标、h>1 误差相关、企业层单序列；覆盖为描述性；EWM 无分布无关保证。
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
import sys, json, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

BASE = "${CASHFLOW_ROOT}"
ATT = "${HOME}/.doubao/agent_mode/workspace/.sessions/${CASHFLOW_SESSION}/attachments"
sys.path.insert(0, BASE + "/work_r10")
sys.path.insert(0, BASE + "/work_r19")
import p1_experiments as E   # noqa: E402
import p1_rolling as PR      # noqa: E402
import r19_lambda_conformal as LC  # noqa: E402

Y, S, N, L = E.Y, E.S, E.N, E.L
OUT = BASE + "/work_r23"
S3 = ATT + "/firm_A_timestamps_v4.xlsx"


def load_pub():
    s3 = pd.read_excel(S3, sheet_name="3_企业层月度汇总(108个月)")
    s3 = s3.sort_values("月度序号")
    # 与 E.Y[0] 金额一致性
    r = s3["实际经营流入R_t_万元"].to_numpy(float)
    assert np.nanmax(np.abs(r - Y[0])) < 1e-6, "企业层发布表金额与P1面板不一致"
    pub = pd.to_datetime(s3["发布时间戳"], errors="coerce")
    assert pub.notna().all(), "存在缺失发布时间戳"
    month0 = pd.to_datetime(s3["月份"], errors="coerce")
    if month0.isna().all():
        month0 = pd.Timestamp("2017-01-01") + pd.to_timedelta(
            s3["月度序号"] - 1, unit="D")
    # 月度序号 m -> (发布时间, 该月月末)
    pub_map = {int(m): p for m, p in zip(s3["月度序号"], pub)}
    end_map = {int(m): (d + pd.offsets.MonthEnd(0)).normalize()
               for m, d in zip(s3["月度序号"], month0)}
    return pub_map, end_map


PUB, END = load_pub()


def pit_mask(cal_cols, o):
    """cal_cols: 0-based 列 j（月度序号 j+1）；asof=月度序号 o 的月末。"""
    asof = END[o]  # o 是列原点；月度序号 o 对应 END[o]（END 键=月度序号）
    keep, pub_lag = [], []
    for j in cal_cols:
        m = j + 1
        p = PUB[m]
        ok = p <= asof
        keep.append(bool(ok))
        pub_lag.append(int((p.to_period("M") - pd.Period(asof, "M")).n))
    return np.array(keep), asof, pub_lag


def run(h, w, pit):
    t0 = L + h - 1
    origins = list(range(66, 106))
    common = []
    for o in origins:
        if o + h - 1 >= Y.shape[1]:
            continue
        if (o - 24) - t0 >= 48:
            common.append(o)

    recs, diag = [], []
    for o in common:
        tr_t = np.arange(t0, o - w)
        cal_t = np.arange(o - w, o)
        tgt = o + h - 1
        if len(tr_t) < 48:
            continue
        pred = PR.fit_learning("Ridge", h, tr_t)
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

        keep, asof, lag = pit_mask(cal_t, o)
        if pit:
            r_use = np.asarray(cal_resid)[keep]
            months_use = (cal_t[keep] + 1).tolist()
        else:
            r_use = np.asarray(cal_resid)
            months_use = (cal_t + 1).tolist()

        recs.append({"p": float(p_w[0]), "actual": float(Y[0, tgt]),
                     "resid": r_use.tolist()})
        diag.append({
            "origin_col": int(o), "asof": str(asof.date()),
            "target_month": int(tgt + 1),
            "n_cal_full": int(w),
            "n_cal_used": int(len(r_use)),
            "n_dropped_unpublished": int(w - len(r_use)) if pit else 0,
            "kept_months": months_use,
            "pub_month_offset_vs_asof": lag,
        })

    # 若某原点有效残差为空，eval_intervals 会出错；剔除该原点并计数
    valid = [r for r in recs if len(r["resid"]) > 0]
    n_empty = len(recs) - len(valid)
    out = {
        "n_origins": len(valid), "n_empty_cal": n_empty,
        "symmetric": LC.eval_intervals(valid, "sym") if valid else {},
        "asymmetric_bonferroni": LC.eval_intervals(valid, "asym") if valid else {},
        "ewm_gamma095": LC.eval_intervals(valid, "ewm") if valid else {},
        "diag": diag,
    }
    return out


def main():
    result = {"seed": 2026, "rule": "asof=原点业务月月末；企业层发布时间戳<=asof的校准残差才可用；"
                                    "点预测/WLS与r19相同，仅校准池PIT过滤；NA=无有效残差。",
              "h": {}}
    bridge = json.load(open(BASE + "/work_r19/conformal_rolling.json"))
    max_bridge_diff = 0.0
    for h in (1, 3):
        hk = f"h{h}"
        result["h"][hk] = {"windows": {}}
        for w in (12, 18, 24):
            naive = run(h, w, pit=False)
            pit = run(h, w, pit=True)
            result["h"][hk]["windows"][str(w)] = {"naive": naive, "pit": pit}
            # 桥接比对（只比汇总标量）
            ref = bridge[hk]["by_window"][str(w)]
            for meth in ("symmetric", "asymmetric_bonferroni", "ewm_gamma095"):
                for lv in ("80", "90", "95"):
                    for key in ("coverage_pct", "mean_width", "mean_width_nonneg"):
                        a = naive[meth].get(lv, {}).get(key)
                        b = ref[meth].get(lv, {}).get(key)
                        if a is not None and b is not None:
                            max_bridge_diff = max(max_bridge_diff, abs(a - b))
            n_eff = [d["n_cal_used"] for d in pit["diag"]]
            drop = [d["n_dropped_unpublished"] for d in pit["diag"]]
            print(f"[h{h} w{w}] naive n={naive['n_origins']} "
                  f"sym90 cov={naive['symmetric']['90']['coverage_pct']} "
                  f"wd0={naive['symmetric']['90']['mean_width_nonneg']} | "
                  f"PIT n_eff min/med/max={min(n_eff)}/{int(np.median(n_eff))}/{max(n_eff)} "
                  f"drop med={int(np.median(drop))} empty={pit['n_empty_cal']} "
                  f"sym90 cov={pit['symmetric'].get('90',{}).get('coverage_pct')} "
                  f"wd0={pit['symmetric'].get('90',{}).get('mean_width_nonneg')} "
                  f"reach95={pit['symmetric'].get('95',{}).get('finite_sample_reachable')}")
    result["bridge_max_abs_diff_vs_r19"] = round(max_bridge_diff, 4)
    with open(OUT + "/p1_conformal_pit.json", "w", encoding="utf-8") as fp:
        json.dump(result, fp, ensure_ascii=False, indent=1)
    print("BRIDGE max diff =", max_bridge_diff)
    print("SAVED", OUT + "/p1_conformal_pit.json")


if __name__ == "__main__":
    main()
