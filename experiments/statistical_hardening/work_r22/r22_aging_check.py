# -*- coding: utf-8 -*-
"""r22 机制排雷（轻量，无 bootstrap）：
1) LOCF 正确性抽查：指定主体/原点/项目，PIT 特征最新值必须等于 asof 前最新已发布业务月真值；
   且各模式评估 actual 序列完全一致（目标对齐不受 PIT/老化影响）。
2) 纯老化对照：naive 业务月协议下，仅把实际派生滞后列按项目再后移 a=0/1/2 个月
   （C 计划/静态/month 不动），标签、目标、训练业务月截断不变，观察 h1/h3 WAPE，
   用于区分“发布可得性修正”与“信息老化/LOCF 平滑”效应。
"""
import sys, json
import numpy as np
import pandas as pd

BASE = "${CASHFLOW_ROOT}"
sys.path.insert(0, BASE + "/work_r19")
sys.path.insert(0, BASE + "/work_r21")
sys.path.insert(0, BASE + "/work_r22")
import r19_infer as R          # noqa
import r22_pit_fixedh as M     # noqa
from r22_pit_walkforward import build_panel, COVER_COLS  # noqa

ORIG8 = R.ORIG8


def wape_for(df, X, groups, h, cuts, pit=False, pub=None):
    asofs = {c: M.month_end(df, c) for c in cuts}
    out = {}
    for g in ("G1", "G3"):
        P, A = [], []
        for cut in cuts:
            p, a, _ = M.run_origin(df, X, groups, g, h, cut, asofs[cut],
                                   pub if pit else df["_pub"], pit, False)
            P.append(p); A.append(a)
        P = np.array(P); A = np.array(A)
        out[g] = round(R.wape_from_ae(np.abs(A - P), A), 3)
    return out, A


def aged_X(df, X_base, a):
    Xa = X_base.copy()
    if a == 0:
        return Xa
    proj = df["项目编号"]
    for c in COVER_COLS:
        Xa[c] = Xa.groupby(proj)[c].shift(a).fillna(0.0)
    return Xa


def locf_unit_check(code="ENT-001", cut=90, pid=None):
    df, X0, groups = M.load_firm(code)
    pub = pd.to_datetime(df["_pub"])
    asof = M.month_end(df, cut)
    Xp = build_panel(df, X0, pub)
    if pid is None:
        pid = df.loc[df["月度序号"] == cut, "项目编号"].iloc[0]
    sub = df[df["项目编号"] == pid].sort_values("月度序号")
    pubok = sub[pub[sub.index] <= asof]
    latest_m = int(pubok["月度序号"].max())
    latest_R = float(sub.loc[sub["月度序号"] == latest_m,
                             "实际经营流入R_t_万元"].iloc[0])
    row = Xp[(df["项目编号"] == pid) & (df["月度序号"] == cut)].iloc[0]
    ok = abs(row["R_lag1"] - latest_R) < 1e-6
    # 未来值不得进入：cut 当月若未发布，lag1 不应等于 R_cut
    r_cut = float(sub.loc[sub["月度序号"] == cut, "实际经营流入R_t_万元"].iloc[0])
    no_future = (row["R_lag1"] != r_cut) or (latest_m == cut)
    return {"pid": pid, "asof": str(asof.date()), "latest_published_month": latest_m,
            "expected_R_lag1": round(latest_R, 2), "panel_R_lag1": round(row["R_lag1"], 2),
            "locf_match": bool(ok), "no_current_unpublished_leak": bool(no_future)}


def main():
    report = {"locf_check": locf_unit_check(), "aging": {}}
    print("LOCF:", report["locf_check"])
    for code in ("ENT-001", "ENT-002", "ENT-003", "ENT-004"):
        df, X0, groups = M.load_firm(code)
        cuts = [o for o in ORIG8 if o + 3 <= int(df["月度序号"].max())]
        pub = pd.to_datetime(df["_pub"])
        report["aging"][code] = {}
        # 校验 actual 一致：naive vs pit
        for h in (1, 3):
            _, A_naive = wape_for(df, X0, groups, h, cuts, pit=False)
            Xp = build_panel(df, X0, pub)
            _, A_pit = wape_for(df, Xp, groups, h, cuts, pit=True, pub=pub)
            same_actual = np.allclose(A_naive, A_pit)
            row = {"actual_identical_naive_vs_pit": bool(same_actual)}
            for a in (0, 1, 2):
                Xa = aged_X(df, X0, a)
                w, _ = wape_for(df, Xa, groups, h, cuts)
                row[f"aging{a}"] = w
            # 真实 PIT LOCF
            wpit, _ = wape_for(df, Xp, groups, h, cuts, pit=True, pub=pub)
            row["pit_locf_k0"] = wpit
            report["aging"][code][f"h{h}"] = row
            print(code, f"h{h}", row, flush=True)
    with open(BASE + "/work_r22/aging_check.json", "w", encoding="utf-8") as fp:
        json.dump(report, fp, ensure_ascii=False, indent=1)
    print("SAVED work_r22/aging_check.json")


if __name__ == "__main__":
    main()
