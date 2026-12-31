# -*- coding: utf-8 -*-
"""r23 固定视野/目标的发布延迟剂量（论文二，四家）。

与 leadtime_anchor 互补：lead-time 表让 k 变化（视野与决策时点同时变），本实验固定
cut、目标 T=cut+h、h 与模型，仅把企业/项目“发布时间戳”整体后移 a 个业务月
（a=0/1/2），同时作用于：
  1) walk-forward LOCF 特征可见性（build_panel）；
  2) 训练标签 R_{m+h} 的发布过滤（run_origin pit=True）。
因此 cut/T/h 完全不变，差异只来自信息可得性（发布更慢、LOCF 更旧、可用标签更少），
是“信息老化/披露延迟”的受控压力反事实，而非实测审批或入账时长，也不是可达精度。

a=0 必须复现 r22 pit_walkforward_all.json 的 G1/G3（容差 0.05 个百分点）。
8 个滚动原点、嵌套项目—月，探索性；不并入 BH/Holm 主检验族。
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
import sys, json, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

BASE = "${CASHFLOW_ROOT}"
sys.path.insert(0, BASE + "/work_r19")
sys.path.insert(0, BASE + "/work_r22")
import r19_infer as R          # noqa: E402
import r22_pit_fixedh as M     # noqa: E402
from r22_pit_walkforward import build_panel  # noqa: E402

ORIG8 = R.ORIG8
OUT = BASE + "/work_r23"
CODES = [("ENT-001", "A"), ("ENT-002", "B"), ("ENT-003", "C"), ("ENT-004", "D")]
HS = (1, 3)
A_SHIFT = (0, 1, 2)


def wape(df, X, groups, g, h, cut, pub_eff, pit):
    asof = M.month_end(df, cut)
    p, a, diag = M.run_origin(df, X, groups, g, h, cut, asof, pub_eff, pit, False)
    return R.wape_from_ae(np.abs(a - p), a), diag


def info_age(df, cut, pub):
    asof = M.month_end(df, cut)
    tmp = pd.DataFrame({"p": df["项目编号"].values, "m": df["月度序号"].values,
                       "ok": (pd.to_datetime(pub) <= asof).values})
    latest = tmp[tmp.ok].groupby("p")["m"].max()
    return float(cut - latest.median())


def run_firm(code):
    df, X0, groups = M.load_firm(code)
    pub0 = pd.to_datetime(df["_pub"])
    res = {"label": M.FIRMS[code]["label"], "h": {}}
    for h in HS:
        res["h"][str(h)] = {"by_delay": {}}
        for a in A_SHIFT:
            pub_a = pub0 + pd.DateOffset(months=a)
            Xp = build_panel(df, X0, pub_a)
            g1, g3, drops, ages = [], [], [], []
            for cut in ORIG8:
                if cut + h > int(df["月度序号"].max()):
                    continue
                w1, d1 = wape(df, Xp, groups, "G1", h, cut, pub_a, True)
                w3, d3 = wape(df, Xp, groups, "G3", h, cut, pub_a, True)
                g1.append(w1); g3.append(w3)
                drops.append(d3.get("n_label_drop", 0))
                if a == 0:
                    ages.append(info_age(df, cut, pub0))
            res["h"][str(h)]["by_delay"][f"plus{a}m"] = {
                "G1_wape": round(float(np.mean(g1)), 3),
                "G3_wape": round(float(np.mean(g3)), 3),
                "label_dropped_per_origin_med": int(np.median(drops)),
            }
            if a == 0:
                d_med = float(np.median(ages))
                res["median_info_age_d"] = d_med
                res["h"][str(h)]["data_horizon_H_data"] = h + d_med
    return res


def main():
    ref = json.load(open(BASE + "/work_r22/pit_walkforward_all.json"))
    out = {"seed": R.SEED,
           "design": "固定cut/T/h，仅发布时间戳后移a月（LOCF+标签过滤同步延迟）；"
                     "受控压力反事实，非实测时长；8原点探索性。",
           "firms": {}}
    maxdiff = 0.0
    for code, lab in CODES:
        print(">>> delay-dose", code, flush=True)
        r = run_firm(code)
        out["firms"][code] = r
        for h in HS:
            row = r["h"][str(h)]["by_delay"]
            print(f"  h{h}: " + " | ".join(
                f"a{a} G1/G3={row[f'plus{a}m']['G1_wape']}/"
                f"{row[f'plus{a}m']['G3_wape']}" for a in A_SHIFT), flush=True)
        # 桥接 a=0 vs r22
        try:
            old = ref["firms"][code]["h"]
            for h in HS:
                for g in ("G1", "G3"):
                    b = r["h"][str(h)]["by_delay"]["plus0m"][f"{g}_wape"]
                    o = old[str(h)]["pit"][g]
                    maxdiff = max(maxdiff, abs(b - o))
        except Exception as e:
            print("  bridge skip:", repr(e)[:120], flush=True)
    out["bridge_max_abs_diff_vs_r22"] = round(maxdiff, 4)
    with open(OUT + "/pub_delay_dose.json", "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)
    print("BRIDGE max diff =", maxdiff)
    print("SAVED", OUT + "/pub_delay_dose.json")


if __name__ == "__main__":
    main()
