# -*- coding: utf-8 -*-
"""r21 跨企业推断补充：BH/Holm 多重校正 + 预测偏差方向。
读取 cross_firm_p2.json 的原始 p；偏差方向用同一 run_origin 重算（确定性，seed 固定）。
"""
import sys, json
import numpy as np
BASE = "${CASHFLOW_ROOT}"
sys.path.insert(0, BASE + "/work_r21")
sys.path.insert(0, BASE + "/work_r19")
import r21_cross_firm_p2 as M  # noqa

res = json.load(open(BASE + "/work_r21/cross_firm_p2.json", encoding="utf-8"))

# 收集主检验：4主体 × h1/h3 × (G3-G1, G4-G3)
rows = []
for code, ph in res["p2_ridge"].items():
    if "error" in ph:
        continue
    for hk in ("h1", "h3"):
        for cmp in ("G3-G1", "G4-G3"):
            x = ph[hk][cmp]
            rows.append({"firm": code, "h": hk, "cmp": cmp,
                         "delta_pp": x["tost"]["delta_point_pp"],
                         "p_raw": x["p_raw"]})

def bh(pvals):
    p = np.asarray(pvals, float); n = len(p)
    order = np.argsort(p); q = np.empty(n)
    prev = 1.0
    for rank in range(n, 0, -1):
        idx = order[rank - 1]
        val = min(prev, p[idx] * n / rank)
        q[idx] = val; prev = val
    return q

def holm(pvals):
    p = np.asarray(pvals, float); n = len(p)
    order = np.argsort(p); adj = np.empty(n); runmax = 0.0
    for rank, idx in enumerate(order, start=1):
        val = (n - rank + 1) * p[idx]
        runmax = max(runmax, val)
        adj[idx] = min(runmax, 1.0)
    return adj

p = [r["p_raw"] for r in rows]
qb = bh(p); qh = holm(p)
for r, a, b in zip(rows, qb, qh):
    r["p_bh"] = round(float(a), 4)
    r["p_holm"] = round(float(b), 4)
    r["sig_raw_05"] = r["p_raw"] < 0.05
    r["sig_bh_05"] = bool(a < 0.05)
    r["sig_holm_05"] = bool(b < 0.05)

# 偏差方向：每主体每步长 G1/G3/G4 的预测合计/实际合计
bias = {}
for f in M.FIRMS:
    code = f["code"]
    try:
        df, X, groups = M.load_firm_features(f["pred_file"], f["s4"], f["s2"], code)
        bias[code] = {}
        for h in (1, 3):
            bias[code][f"h{h}"] = {}
            for g, fc in [("G1", False), ("G3", False), ("G4", True)]:
                sp = sa = 0.0
                for o in M.ORIG8:
                    pp, aa = M.run_origin(df, X, groups, g, h, o, future_c=fc)
                    sp += pp; sa += aa
                bias[code][f"h{h}"][g] = {
                    "pred_sum_wan": round(sp, 1), "actual_sum_wan": round(sa, 1),
                    "bias_pct": round(100 * (sp - sa) / sa, 1)}
    except Exception as e:
        bias[code] = {"error": repr(e)}

out = {"n_tests": len(rows),
       "correction_family": "4主体×2步长×2比较=16个配对DM探索性检验；重叠原点、非独立，校正仅描述性",
       "tests": rows, "bias_direction": bias}
json.dump(out, open(BASE + "/work_r21/cross_firm_stats.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)

print("== BH/Holm (按原始p排序) ==")
for r in sorted(rows, key=lambda z: z["p_raw"]):
    print(f"{r['firm']} {r['h']} {r['cmp']:6s} Δ={r['delta_pp']:+6.2f} "
          f"p={r['p_raw']:.3f} BH={r['p_bh']:.3f} Holm={r['p_holm']:.3f} "
          f"raw*={r['sig_raw_05']} bh*={r['sig_bh_05']}")
print("\n== 预测偏差方向(合计预测-实际)/实际 ==")
for c, hh in bias.items():
    if "error" in hh:
        print(c, "ERR", hh["error"]); continue
    print(c, {h: {g: v["bias_pct"] for g, v in gs.items()} for h, gs in hh.items()})
print("SAVED work_r21/cross_firm_stats.json")
