# -*- coding: utf-8 -*-
"""r21 跨主体分群 WAPE（P2 Ridge 同口径，企业-群两层）。
仅描述性：每群 20 项目 × 8 原点，样本小、原点重叠，不做显著性排名。
"""
import sys, json, warnings
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings("ignore")
BASE = "${CASHFLOW_ROOT}"
sys.path.insert(0, BASE + "/work_r21")
import r21_cross_firm_p2 as M  # noqa


def run_rows(df, X, groups, gname, h, cut, future_c=False):
    months = df["月度序号"].values; proj = df["项目编号"].values
    tgt = df["_target"].values; C = df["_C"].values; Xv = X.values
    col = {c: i for i, c in enumerate(X.columns)}
    cidx = [col[c] for c in groups[gname] if c in col]
    y_al = M.align_vec(tgt, months, proj, h)
    tr = months <= cut - h; pm = months == cut
    Xtr = Xv[tr][:, cidx].copy(); Xp = Xv[pm][:, cidx].copy()
    if future_c:
        cf = M.align_vec(C, months, proj, h)
        Xtr = np.column_stack([Xtr, cf[tr]]); Xp = np.column_stack([Xp, cf[pm]])
    sc = StandardScaler().fit(Xtr)
    mdl = Ridge(alpha=1.0).fit(sc.transform(Xtr), y_al[tr])
    pred = np.maximum(mdl.predict(sc.transform(Xp)), 0)
    grp = df["所属项目群"].values[pm]
    tm = months == cut + h
    amap = dict(zip(proj[tm], tgt[tm]))
    rows = []
    for p, g, pr in zip(proj[pm], grp, pred):
        rows.append((g, pr, amap.get(p, 0.0)))
    return rows


out = {}
for f in M.FIRMS:
    code = f["code"]
    df, X, groups = M.load_firm_features(f["pred_file"], f["s4"], f["s2"], code)
    out[code] = {}
    for h in (1, 3):
        bucket = {}  # (model, group) -> [ae, actual]
        for g, fc in [("G1", False), ("G3", False), ("G4", True)]:
            for o in M.ORIG8:
                for grp, pr, ac in run_rows(df, X, groups, g, h, o, fc):
                    k = (g, grp)
                    bucket.setdefault(k, [0.0, 0.0])
                    bucket[k][0] += abs(ac - pr); bucket[k][1] += ac
        hk = {}
        for (g, grp), (ae, ac) in sorted(bucket.items()):
            hk.setdefault(grp, {})[g] = round(100 * ae / ac, 2) if ac > 0 else None
        out[code][f"h{h}"] = hk
    print(code, json.dumps(out[code], ensure_ascii=False))

json.dump({"note": "企业-群两层WAPE%，8原点汇总；描述性，群内20项目且原点重叠。",
           "by_firm_group": out},
          open(BASE + "/work_r21/cross_firm_group.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print("SAVED work_r21/cross_firm_group.json")
