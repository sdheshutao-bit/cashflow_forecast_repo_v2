# -*- coding: utf-8 -*-
"""r23 固定目标月的 lead-time / 信息锚(l)协议（论文二，四家）。

动机：r21/r22 的 h=1 与 h=3 命中不同目标月，而 B/C/D 企业层序列平稳、WAPE 对原点命中月份
敏感，步长间差异混入“月份构成”；且真实发布滞后使决策月末最新可见业务月 l 早于名义 cut，
名义视野 k 与“从最新数据到目标的实际数据视野 H_data=T-l”不一致。

设计：
- 固定一组共同目标月 TGRID（取 ORIG8 各原点 +3，且不越界）；对每个提前量 k=1/2/3，
  决策业务月 cut=T-k，训练视野 h=k（tr<=cut-k，标签按对应协议），预测同一 T。
  => k=1/2/3 在完全相同的 8 个 T 上评估，actual 序列逐点相同，排除目标月构成差异。
- 两口径：naive=到账月协议（r21 桥接）；pit=walk-forward LOCF + 标签发布过滤（r22）。
- 信息锚诊断：决策月末 asof 下每项目最新已发布业务月 l_i，取企业中位 l，
  信息老化 d=cut-l，实际数据视野 H_data=T-l=k+d。
- 只跑 G1/G3（G4 前视对照已在 r22 充分记录）；8 原点，推断仅描述/探索。

不能声称：固定 T 后 k 仍同时改变视野与决策时信息集，月度发布滞后稳定且无数据修订/vintage
外生变化，观测上无法把“视野”与“信息提前”完全正交；真正正交只能靠固定 cut/T 的受控注入
（G4、发布延迟剂量、噪声/平滑），本脚本给的是 lead-time—信息龄轨迹与耦合的显式分解。
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
import sys, json, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

BASE = "${CASHFLOW_ROOT}"
sys.path.insert(0, BASE + "/work_r19")
sys.path.insert(0, BASE + "/work_r21")
sys.path.insert(0, BASE + "/work_r22")
import r19_infer as R          # noqa: E402
import r22_pit_fixedh as M     # noqa: E402
from r22_pit_walkforward import build_panel  # noqa: E402

ORIG8 = R.ORIG8
OUT = BASE + "/work_r23"
CODES = [("ENT-001", "A"), ("ENT-002", "B"), ("ENT-003", "C"), ("ENT-004", "D")]
KS = (1, 2, 3)


def info_age(df, cut, pub):
    asof = M.month_end(df, cut)
    months = df["月度序号"].values
    proj = df["项目编号"].values
    avail = (pd.to_datetime(pub) <= asof).values
    tmp = pd.DataFrame({"p": proj, "m": months, "ok": avail})
    latest = tmp[tmp.ok].groupby("p")["m"].max()
    l_med = float(latest.median())
    return {"cut": int(cut), "asof": str(asof.date()),
            "l_median_month": l_med, "d_age_months": float(cut - l_med),
            "l_min": float(latest.min()), "l_max": float(latest.max())}


def eval_k(df, X, groups, k, targets, pit, pub):
    P1, P3, A = [], [], []
    ages = []
    for T in targets:
        cut = T - k
        asof = M.month_end(df, cut)
        kw = dict(h=k, cut=cut, asof=asof, pub_eff=pub, pit=pit)
        p1, a1, _ = M.run_origin(df, X, groups, "G1", future_c=False, **kw)
        p3, a3, _ = M.run_origin(df, X, groups, "G3", future_c=False, **kw)
        P1.append(p1); P3.append(p3); A.append(a1)
        ages.append(info_age(df, cut, pub))  # 每个 k 的决策月不同，分别计信息龄
    P1, P3, A = map(np.array, (P1, P3, A))
    d_med = float(np.median([x["d_age_months"] for x in ages]))
    return {
        "G1_wape": round(R.wape_from_ae(np.abs(A - P1), A), 3),
        "G3_wape": round(R.wape_from_ae(np.abs(A - P3), A), 3),
        "G1_pred": [round(float(x), 1) for x in P1],
        "G3_pred": [round(float(x), 1) for x in P3],
        "actual": [round(float(x), 1) for x in A],
        "median_info_age_d": d_med,
        "data_horizon_H_data": k + d_med,
        "age_by_origin": ages,
    }


def run_firm(code):
    df, X0, groups = M.load_firm(code)
    pub = pd.to_datetime(df["_pub"])
    maxm = int(df["月度序号"].max())
    targets = [o + 3 for o in ORIG8 if o + 3 <= maxm]  # 共同 T（k=1/2/3 均不越界）
    Xp = build_panel(df, X0, pub)
    res = {"label": M.FIRMS[code]["label"], "target_months": targets,
           "n_targets": len(targets), "k": {}}
    for k in KS:
        res["k"][str(k)] = {
            "naive": eval_k(df, X0, groups, k, targets, False, pub),
            "pit": eval_k(df, Xp, groups, k, targets, True, pub),
        }
    # 信息龄以 PIT 口径各 k 决策月分别给出（naive 不按发布过滤，仅诊断用同一发布表）
    res["info_age_d_by_k"] = {
        str(k): res["k"][str(k)]["pit"]["median_info_age_d"] for k in KS}
    res["data_horizon_H_by_k"] = {
        str(k): res["k"][str(k)]["pit"]["data_horizon_H_data"] for k in KS}
    return res


def main():
    out = {"seed": R.SEED,
           "design": "固定共同目标月T；k=1/2/3决策月cut=T-k；naive到账协议 vs PIT-LOCF；"
                     "l=决策月末最新已发布业务月中位，d=cut-l，H_data=T-l=k+d。",
           "note": "8共同目标原点，探索性；k同时改变视野与信息集，不能据此声称完全正交；"
                   "正交反事实见G4/发布延迟剂量。",
           "firms": {}}
    for code, _ in CODES:
        print(">>> lead-time", code, flush=True)
        try:
            out["firms"][code] = run_firm(code)
            f = out["firms"][code]
            for k in KS:
                b = f["k"][str(k)]
                print(f"  k{k} naive G1/G3={b['naive']['G1_wape']}/{b['naive']['G3_wape']} "
                      f"pit={b['pit']['G1_wape']}/{b['pit']['G3_wape']}", flush=True)
            print("  d_by_k=", f["info_age_d_by_k"], "H_by_k=", f["data_horizon_H_by_k"], flush=True)
        except Exception as e:
            import traceback
            out["firms"][code] = {"error": repr(e), "tb": traceback.format_exc()[-1400:]}
            print("ERROR", repr(e), flush=True)
    with open(OUT + "/leadtime_anchor.json", "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)
    print("SAVED", OUT + "/leadtime_anchor.json")


if __name__ == "__main__":
    main()
