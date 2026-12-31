# -*- coding: utf-8 -*-
"""r25 深度复核第一批：推断设定网格 + 峰值稳健 + 超参/LOCF 敏感性 + 数字血缘。

红线：
- 不覆盖 r10/r19/r22/r23 任何既有 JSON；结果只写 work_r25/r25_robust.json。
- 所有点序列来自 pit_walkforward_all.json（r22 主口径）或当场重跑（alpha/LOCF），
  重跑必须先通过桥接断言（alpha=1、LOCF 无限、naive/pit0 复现 r22 WAPE）。
- 8 个稀疏原点（步长 6）、4 主体嵌套面板；全部为探索性小样本结果，不造数。
- C0 独立初始排程、真实变更/审批字段不存在：本脚本不做该实验，只在字段核查里登记。
"""
import sys, json, math, warnings
import numpy as np
import pandas as pd
from scipy import stats
warnings.filterwarnings("ignore")

BASE = "${CASHFLOW_ROOT}"
sys.path.insert(0, BASE + "/work_r19")
sys.path.insert(0, BASE + "/work_r21")
sys.path.insert(0, BASE + "/work_r22")
import r19_infer as R          # noqa: E402
import r22_pit_fixedh as M     # noqa: E402

SEED = 2026
ORIG8 = R.ORIG8
OUT = BASE + "/work_r25"

r22 = json.load(open(BASE + "/work_r22/pit_walkforward_all.json", encoding="utf-8"))
r19 = json.load(open(BASE + "/work_r19/inference_results.json", encoding="utf-8"))
r23 = json.load(open(BASE + "/work_r23/leadtime_anchor.json", encoding="utf-8"))
p1m = json.load(open(BASE + "/work_r10/p1_month.json", encoding="utf-8"))


# ----------------------------------------------------------------------
# 1) 推断设定网格：HAC lag {0,h-1} × bootstrap block {1,h}
# ----------------------------------------------------------------------
def dm_lag(resid1, resid2, h, lag):
    """d=|e1|-|e2|；lag=0 用 IID 样本方差；lag=h-1 用 r19.dm_p2 等权自协方差和。
    Harvey 小样本修正因子仍按预测步长 h（与 r19 一致）。"""
    e1 = np.asarray(resid1, float); e2 = np.asarray(resid2, float)
    n = len(e1)
    d = np.abs(e1) - np.abs(e2)
    db = d.mean()
    if lag <= 0:
        vd = np.var(d, ddof=1)
    else:
        gs = [np.mean((d - db) ** 2)]
        for k in range(1, lag + 1):
            gs.append(np.mean((d[k:] - db) * (d[:-k] - db)))
        vd = gs[0] + 2 * sum(gs[1:])
        if (not np.isfinite(vd)) or vd <= 0:
            vd = np.var(d, ddof=1)
    st = db / math.sqrt(max(vd, 1e-12) / n)
    corr = (n + 1 - 2 * h + h * (h - 1) / n) / n
    st *= math.sqrt(max(corr, 1e-12))
    p = 2 * stats.t.sf(abs(st), df=n - 1)
    return {"stat": round(float(st), 4), "p": round(float(p), 4), "lag": lag}


def infer_grid(P1, A1, P2, A2, h, n_boot=5000):
    """比较模型2相对模型1：G3-G1 或 G4-G3。返回两种 HAC、两种块长。"""
    P1 = np.asarray(P1); P2 = np.asarray(P2); A = np.asarray(A1)
    ae1 = np.abs(A - P1); ae2 = np.abs(A - P2)
    r1 = A - P1; r2 = A - P2
    lags = {"iid_lag0": dm_lag(r1, r2, h, 0),
            "hac_hminus1": dm_lag(r1, r2, h, h - 1)}
    blocks = {}
    for bl in sorted({1, h}):
        boot = R.boot_wape_diff(ae1, ae2, A, n_boot, bl, seed=SEED)
        ci95 = [round(float(np.percentile(boot, 2.5)), 3),
                round(float(np.percentile(boot, 97.5)), 3)]
        lo90, hi90 = np.percentile(boot, [5, 95])
        # 经验 TOST p（与 r19 同定义），δ=1pp 主界
        d = boot
        p_tost1 = round(max(float(np.mean(d < -1.0)), float(np.mean(d > 1.0))), 4)
        blocks[f"block{bl}"] = {
            "ci95": ci95,
            "ci90": [round(float(lo90), 3), round(float(hi90), 3)],
            "equiv_1pp": bool(lo90 >= -1.0 and hi90 <= 1.0),
            "tost_emp_p_1pp": p_tost1,
            "n_eff_blocks_approx": round(len(A) / bl, 1),
        }
    delta = R.wape_from_ae(ae2, A) - R.wape_from_ae(ae1, A)
    return {"delta_WAPE_pp": round(float(delta), 3),
            "dm": lags, "bootstrap": blocks}


def leave_one_out(P, A):
    P = np.asarray(P); A = np.asarray(A)
    ae = np.abs(A - P)
    wape = float(ae.sum() / A.sum() * 100)
    iA = int(np.argmax(A)); iE = int(np.argmax(ae))
    def wape_excl(i):
        m = np.ones(len(A), bool); m[i] = False
        return float(ae[m].sum() / A[m].sum() * 100)
    ape = ae / np.maximum(A, 1e-9) * 100
    return {
        "n": int(len(A)),
        "wape": round(wape, 3),
        "median_APE_pct": round(float(np.median(ape)), 2),
        "max_actual_idx_origin_order": iA,
        "max_actual": round(float(A[iA]), 1),
        "ae_at_max_actual": round(float(ae[iA]), 1),
        "ae_share_at_max_actual_pct": round(float(ae[iA] / ae.sum() * 100), 1),
        "wape_excl_max_actual_month": round(wape_excl(iA), 3),
        "max_ae_idx_origin_order": iE,
        "max_ae": round(float(ae[iE]), 1),
        "max_ae_share_of_total_pct": round(float(ae[iE] / ae.sum() * 100), 1),
        "wape_excl_max_ae_month": round(wape_excl(iE), 3),
    }


p2_grid = {}
for code, fobj in r22["firms"].items():
    if "h" not in fobj:
        p2_grid[code] = {"error": fobj.get("error", "no h")}
        continue
    lab = fobj.get("label", code)
    p2_grid[code] = {"label": lab, "h": {}}
    for h in (1, 3):
        hk = f"h{h}"
        node = fobj["h"][hk]
        hout = {}
        for proto in ("naive", "pit_locf_k0"):
            if proto not in node:
                continue
            md = node[proto]["models"]
            hout[proto] = {
                "G3_G1": infer_grid(md["G1"]["pred"], md["G1"]["actual"],
                                    md["G3"]["pred"], md["G3"]["actual"], h),
                "G4_G3": infer_grid(md["G3"]["pred"], md["G3"]["actual"],
                                    md["G4"]["pred"], md["G4"]["actual"], h),
                "loo_G3": leave_one_out(md["G3"]["pred"], md["G3"]["actual"]),
            }
        p2_grid[code]["h"][hk] = hout


# ----------------------------------------------------------------------
# 2) A 主体 Ridge alpha 网格 + LOCF 填充上限（当场重跑，带桥接断言）
# ----------------------------------------------------------------------
def build_panel_cap(df, X_base, pub_eff, cap=None):
    """复刻 r22_pit_walkforward.build_panel，仅给 LOCF 加连续填充上限 cap（月）。
    cap=None 时必须与原函数逐值一致（桥接）。"""
    months = df["月度序号"].values
    pub = pd.to_datetime(pub_eff)
    uniq_m = np.sort(df["月度序号"].unique())
    me = {m: M.month_end(df, int(m)) for m in uniq_m}
    raw = {n: pd.to_numeric(df[c], errors="coerce").astype(float)
           for n, c in W_DERIVED.items()}
    col_idx = {c: i for i, c in enumerate(X_base.columns)}
    Xarr = X_base.values.copy()
    for m in uniq_m:
        asof = me[int(m)]
        avail = (pub <= asof).values
        rowmask = months == m
        feats = {}
        for n, ser in raw.items():
            v = ser.values.copy(); v[~avail] = np.nan
            s = pd.Series(v, index=df.index)
            if cap is None:
                s = s.groupby(df["项目编号"]).ffill()
                gs = s.groupby(df["项目编号"])
            else:
                s = s.groupby(df["项目编号"]).ffill(limit=cap)
                gs = s.groupby(df["项目编号"])
            if n in ("R", "O", "NCF"):
                for k in (1, 2, 3):
                    feats[f"{n}_lag{k}"] = gs.shift(k).values
                feats[f"{n}_rollmean3"] = gs.shift(1).rolling(3).mean().values
            else:
                feats["D_rollmean3"] = gs.shift(1).rolling(3).mean().values
        for c, vals in feats.items():
            Xarr[rowmask, col_idx[c]] = np.nan_to_num(
                vals[rowmask], nan=0.0, posinf=0.0, neginf=0.0)
    return pd.DataFrame(Xarr, columns=X_base.columns, index=X_base.index)


W_DERIVED = {"R": "实际经营流入R_t_万元", "O": "实际产值_万元",
             "NCF": "月度净现金流_万元", "D": "回款偏差D_t_万元"}


def eval_g3(df, X, groups, h, cuts, asofs, pub, pit, alpha):
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    months = df["月度序号"].values; proj = df["项目编号"].values
    tgt = pd.to_numeric(df["实际经营流入R_t_万元"], errors="coerce").fillna(0.0).values
    Xv = X.values
    col = {c: i for i, c in enumerate(X.columns)}
    cidx = [col[c] for c in groups["G3"] if c in col]
    lk = pd.DataFrame({"m": months, "p": proj, "v": tgt}).set_index(["p", "m"])["v"]

    def align_target(vals, dh):
        mp = dict(zip(list(zip(proj, months)), vals))
        return np.array([mp.get((p, m + dh), 0.0) for p, m in zip(proj, months)])

    y_al = align_target(tgt, h)
    P, A = [], []
    for cut in cuts:
        asof = asofs[cut]
        tr = months <= cut - h
        if pit:
            pubmap = dict(zip(list(zip(proj, months)), pd.to_datetime(pub).values))
            lab_ok = np.array([pubmap.get((p, m + h), pd.NaT) <= np.datetime64(asof)
                               for p, m in zip(proj, months)])
            tr = tr & lab_ok
        pm = months == cut
        Xtr = Xv[tr][:, cidx]; Xp = Xv[pm][:, cidx]
        sc = StandardScaler().fit(Xtr)
        mdl = Ridge(alpha=alpha).fit(sc.transform(Xtr), y_al[tr])
        pred = np.maximum(mdl.predict(sc.transform(Xp)), 0)
        P.append(pred.sum())
        tm = months == cut + h
        amap = dict(zip(proj[tm], tgt[tm]))
        pids = proj[pm]
        A.append(np.array([amap.get(p, 0.0) for p in pids]).sum())
    P = np.array(P); A = np.array(A)
    return {"wape": round(R.wape_from_ae(np.abs(A - P), A), 3),
            "pred": [round(float(x), 2) for x in P],
            "actual": [round(float(x), 2) for x in A]}


alpha_locf = {"firm": "A", "alpha_grid": [0.1, 1.0, 10.0],
              "locf_cap_grid": [None, 2, 3], "h": {}}
try:
    dfA, Xnaive, groupsA = M.load_firm("ENT-001")
    cutsA = [o for o in ORIG8 if o + 3 <= int(dfA["月度序号"].max())]
    asofsA = {c: M.month_end(dfA, c) for c in cutsA}
    pubA = pd.to_datetime(dfA["_pub"])
    # 桥接：无限 LOCF 面板 == r22 walkforward 原面板
    import r22_pit_walkforward as W
    X_inf = build_panel_cap(dfA, Xnaive, pubA, None)
    X_ref = W.build_panel(dfA, Xnaive, pubA)
    bridge_x = bool(np.allclose(X_inf.values, X_ref.values, atol=1e-8, equal_nan=True))
    alpha_locf["bridge_panel_allclose"] = bridge_x

    for h in (1, 3):
        hk = f"h{h}"
        node = r22["firms"]["ENT-001"]["h"][hk]
        hres = {"naive_alpha": {}, "pit0_locf_alpha1": {}}
        for a in (0.1, 1.0, 10.0):
            hres["naive_alpha"][str(a)] = eval_g3(
                dfA, Xnaive, groupsA, h, cutsA, asofsA, pubA, False, a)
        # PIT：cap None/2/3，alpha=1
        for cap in (None, 2, 3):
            Xc = X_inf if cap is None else build_panel_cap(dfA, Xnaive, pubA, cap)
            key = "inf" if cap is None else f"cap{cap}"
            hres["pit0_locf_alpha1"][key] = eval_g3(
                dfA, Xc, groupsA, h, cutsA, asofsA, pubA, True, 1.0)
        # 桥接 WAPE
        ref_naive = node["naive"]["models"]["G3"]["wape"]
        ref_pit = node["pit_locf_k0"]["models"]["G3"]["wape"]
        got_naive = hres["naive_alpha"]["1.0"]["wape"]
        got_pit = hres["pit0_locf_alpha1"]["inf"]["wape"]
        hres["bridge_wape"] = {
            "r22_naive_G3": ref_naive, "rerun_naive_alpha1": got_naive,
            "naive_diff": round(abs(ref_naive - got_naive), 3),
            "r22_pit0_G3": ref_pit, "rerun_pit_inf": got_pit,
            "pit_diff": round(abs(ref_pit - got_pit), 3),
            "pass": abs(ref_naive - got_naive) < 0.05
                    and abs(ref_pit - got_pit) < 0.05}
        alpha_locf["h"][hk] = hres
except Exception as e:
    import traceback
    alpha_locf["error"] = repr(e)
    alpha_locf["tb"] = traceback.format_exc()[-1500:]


# ----------------------------------------------------------------------
# 3) P1 峰值/留一稳健（Ridge 为代表，Base 与 WLS）
# ----------------------------------------------------------------------
p1_loo = {}
for hk in ("h1", "h3"):
    recs = p1m[hk]["Ridge"]["records"]
    A = np.array([r["actual0"] for r in recs])
    p1_loo[hk] = {"n": len(recs)}
    for meth in ("Base", "WLS"):
        ae = np.array([r[f"ae_{meth}"] for r in recs])
        # 记录仅存绝对误差与实际值，留一/APE 直接基于 ae/A 计算，无需还原预测符号
        wape = float(ae.sum() / A.sum() * 100)
        iA = int(np.argmax(A)); iE = int(np.argmax(ae))
        def excl(i):
            m = np.ones(len(A), bool); m[i] = False
            return float(ae[m].sum() / A[m].sum() * 100)
        ape = ae / np.maximum(A, 1e-9) * 100
        p1_loo[hk][meth] = {
            "wape": round(wape, 3),
            "median_APE_pct": round(float(np.median(ape)), 2),
            "max_actual": round(float(A[iA]), 1),
            "ae_share_at_max_actual_pct": round(float(ae[iA] / ae.sum() * 100), 1),
            "wape_excl_max_actual_month": round(excl(iA), 3),
            "max_ae_share_of_total_pct": round(float(ae[iE] / ae.sum() * 100), 1),
            "wape_excl_max_ae_month": round(excl(iE), 3),
        }


# ----------------------------------------------------------------------
# 4) 数字血缘（A 主体；只取已落盘数字，标注协议，不混原点）
# ----------------------------------------------------------------------
def g(d, *ks, default=None):
    for k in ks:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d

lineage = {"firm": "A", "rows": []}
# r19 = ORIG8 到账协议 Ridge
for h in ("h1", "h3"):
    pn = r19["P2_ridge"][h]
    lineage["rows"].append({
        "h": h, "protocol": "到账月滞后协议；8原点(60..102步长6)；Ridge α=1",
        "G1": pn["G1"]["wape"], "G3": pn["G3"]["wape"], "G4": pn["G4"]["wape"],
        "source": "r19/inference_results.json"})
# r22 = 同 ORIG8，naive 桥接 + 严格PIT
for h in ("h1", "h3"):
    node = r22["firms"]["ENT-001"]["h"][h]
    lineage["rows"].append({
        "h": h, "protocol": "r22 walk-forward 到账桥接(naive)",
        "G3": node["naive"]["models"]["G3"]["wape"],
        "G4": node["naive"]["models"]["G4"]["wape"],
        "source": "r22/pit_walkforward_all.json"})
    lineage["rows"].append({
        "h": h, "protocol": "r22 严格发布日PIT+LOCF(k=0)",
        "G3": node["pit_locf_k0"]["models"]["G3"]["wape"],
        "G4": node["pit_locf_k0"]["models"]["G4"]["wape"],
        "source": "r22/pit_walkforward_all.json"})
# r23 = 共同目标月、偏移决策月
for k in ("1", "2", "3"):
    for hlabel in ("naive",):
        blk = r23["firms"]["ENT-001"]["k"][k][hlabel]
        lineage["rows"].append({
            "h": f"k{k}", "protocol": f"r23 固定目标月T=ORIG8+3，cut=T-{k}（偏移网格，非ORIG8）",
            "G1": blk.get("G1_wape"), "G3": blk.get("G3_wape"),
            "source": "r23/leadtime_anchor.json"})

field_audit = {
    "independent_C0_future_schedule_column": False,
    "note_C0": "面板仅有单一计划基线回款C_t（含已批复变更口径），无签订时初始版本的分月排程C0_t，"
               "无法在不引入未来变更的前提下构造C0未来路径；该实验需合同版本快照/初始付款计划字段。",
    "change_events_all_zero": True,
    "contract_version_unique": "V1.0",
    "approval_leadtime_field": "仅有申请/批复/入账/发布时间戳；申请-批复约5天为内部审批，"
                               "批复-入账主要为合同账期与收款时滞，非真实审批时长实验。",
}

out = {"seed": SEED,
       "scope": "r25 深度复核第一批；探索性，不替换 r19/r21/r22/r23 主表。",
       "p2_inference_grid_and_loo": p2_grid,
       "alpha_locf_rerun": alpha_locf,
       "p1_leave_one_out": p1_loo,
       "lineage_A": lineage,
       "field_audit": field_audit}
with open(OUT + "/r25_robust.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)

# 打印摘要
print("=== P2 A 推断网格 ===")
for h in ("h1", "h3"):
    for proto in ("naive", "pit_locf_k0"):
        b = p2_grid["ENT-001"]["h"][h][proto]
        for cmp in ("G3_G1", "G4_G3"):
            x = b[cmp]
            print(f"{h} {proto:12s} {cmp}: Δ={x['delta_WAPE_pp']:+.3f} "
                  f"p_lag0={x['dm']['iid_lag0']['p']:.3f} "
                  f"p_hac={x['dm']['hac_hminus1']['p']:.3f} "
                  f"CI95 b1={x['bootstrap']['block1']['ci95']} "
                  f"b{h[1:]}={x['bootstrap'][f'block{h[1:]}']['ci95']} "
                  f"eq1 b1={x['bootstrap']['block1']['equiv_1pp']} "
                  f"b{h[1:]}={x['bootstrap'][f'block{h[1:]}']['equiv_1pp']}")
        l = b["loo_G3"]
        print(f"    LOO G3 WAPE={l['wape']} medAPE={l['median_APE_pct']} "
              f"exclMaxA={l['wape_excl_max_actual_month']} "
              f"exclMaxAE={l['wape_excl_max_ae_month']} "
              f"maxAshare={l['ae_share_at_max_actual_pct']}%")
print("\n=== alpha/LOCF 重跑 ===")
if "error" in alpha_locf:
    print("ERROR", alpha_locf["error"], alpha_locf.get("tb", "")[-800:])
else:
    print("panel allclose:", alpha_locf["bridge_panel_allclose"])
    for h in ("h1", "h3"):
        hr = alpha_locf["h"][h]
        print(h, "bridge", hr["bridge_wape"])
        print("  naive α:", {k: v["wape"] for k, v in hr["naive_alpha"].items()})
        print("  pit  cap:", {k: v["wape"] for k, v in hr["pit0_locf_alpha1"].items()})
print("\n=== P1 LOO ===")
print(json.dumps(p1_loo, ensure_ascii=False, indent=1))
print("\nSAVED", OUT + "/r25_robust.json")
