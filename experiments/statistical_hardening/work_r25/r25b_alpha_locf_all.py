# -*- coding: utf-8 -*-
"""r25b：四家主体 Ridge alpha 网格 + LOCF 填充上限敏感性（点 WAPE）。
复用 r22 加载/月末/训练口径；alpha=1、LOCF=inf 必须复现 r22 walkforward k0/naive。"""
import sys, json, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
BASE = "${CASHFLOW_ROOT}"
sys.path.insert(0, BASE + "/work_r19"); sys.path.insert(0, BASE + "/work_r22")
import r19_infer as R
import r22_pit_fixedh as M
import r22_pit_walkforward as W

ORIG8 = R.ORIG8
r22 = json.load(open(BASE + "/work_r22/pit_walkforward_all.json", encoding="utf-8"))
DERIVED = W.DERIVED


def panel_cap(df, X_base, pub, cap):
    months = df["月度序号"].values
    pub = pd.to_datetime(pub)
    uniq = np.sort(df["月度序号"].unique())
    me = {m: M.month_end(df, int(m)) for m in uniq}
    raw = {n: pd.to_numeric(df[c], errors="coerce").astype(float) for n, c in DERIVED.items()}
    cidx = {c: i for i, c in enumerate(X_base.columns)}
    Xa = X_base.values.copy()
    for m in uniq:
        avail = (pub <= me[int(m)]).values
        rm = months == m
        feats = {}
        for n, ser in raw.items():
            v = ser.values.copy(); v[~avail] = np.nan
            s = pd.Series(v, index=df.index)
            s = s.groupby(df["项目编号"]).ffill(limit=cap) if cap else \
                s.groupby(df["项目编号"]).ffill()
            gs = s.groupby(df["项目编号"])
            if n in ("R", "O", "NCF"):
                for k in (1, 2, 3):
                    feats[f"{n}_lag{k}"] = gs.shift(k).values
                feats[f"{n}_rollmean3"] = gs.shift(1).rolling(3).mean().values
            else:
                feats["D_rollmean3"] = gs.shift(1).rolling(3).mean().values
        for c, vals in feats.items():
            Xa[rm, cidx[c]] = np.nan_to_num(vals[rm], nan=0.0, posinf=0.0, neginf=0.0)
    return pd.DataFrame(Xa, columns=X_base.columns, index=X_base.index)


def g3_wape(df, X, groups, h, cuts, asofs, pub, pit, alpha):
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    months = df["月度序号"].values; proj = df["项目编号"].values
    tgt = pd.to_numeric(df["实际经营流入R_t_万元"], errors="coerce").fillna(0.0).values
    Xv = X.values; col = {c: i for i, c in enumerate(X.columns)}
    ci = [col[c] for c in groups["G3"] if c in col]
    ymap = dict(zip(list(zip(proj, months)), tgt))
    y_al = np.array([ymap.get((p, m + h), 0.0) for p, m in zip(proj, months)])
    P, A = [], []
    pubv = pd.to_datetime(pub).values
    for cut in cuts:
        asof = asofs[cut]
        tr = months <= cut - h
        if pit:
            pm_map = dict(zip(list(zip(proj, months)), pubv))
            ok = np.array([pm_map.get((p, m + h), pd.NaT) <= np.datetime64(asof)
                           for p, m in zip(proj, months)])
            tr = tr & ok
        pm = months == cut
        sc = StandardScaler().fit(Xv[tr][:, ci])
        md = Ridge(alpha=alpha).fit(sc.transform(Xv[tr][:, ci]), y_al[tr])
        pred = np.maximum(md.predict(sc.transform(Xv[pm][:, ci])), 0)
        P.append(pred.sum())
        tm = months == cut + h
        amap = dict(zip(proj[tm], tgt[tm]))
        A.append(np.array([amap.get(p, 0.0) for p in proj[pm]]).sum())
    P = np.array(P); A = np.array(A)
    return round(R.wape_from_ae(np.abs(A - P), A), 3)


out = {"seed": R.SEED, "firms": {}}
for code, cfg in M.FIRMS.items():
    print(">>>", code, flush=True)
    df, X0, groups = M.load_firm(code)
    cuts = [o for o in ORIG8 if o + 3 <= int(df["月度序号"].max())]
    asofs = {c: M.month_end(df, c) for c in cuts}
    pub = pd.to_datetime(df["_pub"])
    Xinf = panel_cap(df, X0, pub, None)
    Xref = W.build_panel(df, X0, pub)
    xclose = bool(np.allclose(Xinf.values, Xref.values, atol=1e-8, equal_nan=True))
    fres = {"label": cfg["label"], "panel_allclose": xclose, "h": {}}
    for h in (1, 3):
        node = r22["firms"][code]["h"][f"h{h}"]
        naive_a = {str(a): g3_wape(df, X0, groups, h, cuts, asofs, pub, False, a)
                   for a in (0.1, 1.0, 10.0)}
        pit_cap = {}
        for cap in (None, 2, 3):
            Xc = Xinf if cap is None else panel_cap(df, X0, pub, cap)
            pit_cap["inf" if cap is None else f"cap{cap}"] = g3_wape(
                df, Xc, groups, h, cuts, asofs, pub, True, 1.0)
        ref_n = node["naive"]["models"]["G3"]["wape"]
        ref_p = node["pit_locf_k0"]["models"]["G3"]["wape"]
        fres["h"][f"h{h}"] = {
            "naive_alpha": naive_a, "pit_locf_cap": pit_cap,
            "bridge": {"r22_naive": ref_n, "rerun": naive_a["1.0"],
                       "diff": round(abs(ref_n - naive_a["1.0"]), 3),
                       "r22_pit": ref_p, "rerun_pit": pit_cap["inf"],
                       "diff_pit": round(abs(ref_p - pit_cap["inf"]), 3),
                       "pass": abs(ref_n - naive_a["1.0"]) < .05
                               and abs(ref_p - pit_cap["inf"]) < .05}}
        print(f" h{h}", naive_a, pit_cap, "bridge", fres["h"][f"h{h}"]["bridge"]["pass"],
              flush=True)
    out["firms"][code] = fres

with open(BASE + "/work_r25/r25_alpha_locf.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print("SAVED work_r25/r25_alpha_locf.json")
