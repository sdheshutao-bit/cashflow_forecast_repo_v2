# -*- coding: utf-8 -*-
"""r19 统计加固（第一批，不依赖任何新字段）。

输入（全部为既有真实结果/数据，只读）：
- work_r10/p1_month.json  : P1 月频滚动 40/38 原点逐方法绝对误差 records
- work_r10/p1_quarter.json: P1 季频不重叠 14/13 原点（稳健性）
- work_r10/p2_pred_results.json: P2 多模型汇总 DM（用于 BH 扩展族）
- work_review/firm_A_panel.xlsx + rebuild_a_data: 仅用于重跑 Ridge 8 原点，
  导出企业层逐原点 (P,A)，因为 P2 JSON 未存原点序列。

输出 work_r19/inference_results.json。

方法学边界（务必随结果一起引用，不得在论文中升级表述）：
- 8 个滚动原点、训练窗高度重叠；所有区间为探索性，不构成强显著性证据。
- BH/Holm 只对“已计算的名义 p”做多重性校正，不改变效应量。
- TOST 等价界 δ 为研究者预设的 WAPE 百分点阈值（敏感性 0.5/1.0/2.0pp），
  不是期刊/行业公认标准；n=8 时区间很宽，“不能拒绝不等价”不等于“证明有差异”。
- MCS 为自实现的块自助 range-statistic 近似（Hansen-Lunde-Nason 思路），
  未经 R `MCS` 包交叉验证；小样本下预期几乎所有模型都留在置信集，功效极低。
"""
import sys, json, math, warnings
import numpy as np
warnings.filterwarnings("ignore")

BASE = "${CASHFLOW_ROOT}"
R10 = BASE + "/work_r10"
R19 = BASE + "/work_r19"
SEED = 2026
ORIG8 = [60, 66, 72, 78, 84, 90, 96, 102]
METHODS = ["Base", "BU", "OLS", "WLS", "MinT"]

rng_master = np.random.default_rng(SEED)


# ----------------------------------------------------------------------
# 基础统计
# ----------------------------------------------------------------------
def dm_abs(ae_base, ae_m, h=1):
    """与 p1_lib.dm_abs 同口径：d=|e_base|-|e_m|，HAC 截断 h-1 + Harvey 修正。"""
    from scipy import stats
    d = np.asarray(ae_base, float) - np.asarray(ae_m, float)
    n = len(d)
    db = d.mean()
    if h <= 1:
        lrv = np.var(d, ddof=1)
    else:
        lrv = np.mean((d - db) ** 2)
        for k in range(1, h):
            gk = np.mean((d[k:] - db) * (d[:-k] - db))
            lrv += 2 * (1 - k / h) * gk
        lrv = max(lrv, 1e-12)
    raw = db / math.sqrt(max(lrv, 1e-12) / n)
    corr = (n + 1 - 2 * h + h * (h - 1) / n) / n
    stat = raw * math.sqrt(max(corr, 1e-12))
    p = 2 * (1 - stats.t.cdf(abs(stat), n - 1))
    return float(stat), float(p), float(db)


def dm_p2(resid1, resid2, h=1):
    """逐字复刻 work_r10/p2_models.dm（P2 论文锁定口径）。
    传入残差 e=A-P；d=|e1|-|e2|；h>1 用等权自协方差和，非 Bartlett 核。"""
    from scipy import stats
    e1 = np.asarray(resid1, float); e2 = np.asarray(resid2, float)
    n = len(e1)
    d = np.abs(e1) - np.abs(e2)
    db = d.mean()
    if h <= 1:
        vd = np.var(d, ddof=1)
    else:
        gs = [np.mean((d - db) ** 2)]
        for k in range(1, h):
            gs.append(np.mean((d[k:] - db) * (d[:-k] - db)))
        vd = gs[0] + 2 * sum(gs[1:])
        if not np.isfinite(vd) or vd <= 0:
            vd = np.var(d, ddof=1)
    st = db / math.sqrt(max(vd, 1e-12) / n)
    corr = (n + 1 - 2 * h + h * (h - 1) / n) / n
    st *= math.sqrt(max(corr, 1e-12))
    p = 2 * stats.t.sf(abs(st), df=n - 1)
    return float(st), float(p)


def bh_adjust(pvals):
    """Benjamini-Hochberg。返回与输入等长的 q（FDR 校正 p）。"""
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q_sorted = ranked * m / (np.arange(m) + 1)
    q_sorted = np.minimum.accumulate(q_sorted[::-1])[::-1]
    q_sorted = np.clip(q_sorted, 0, 1)
    q = np.empty(m)
    q[order] = q_sorted
    return q.tolist()


def holm_adjust(pvals):
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    q_sorted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p[idx]
        running = max(running, val)
        q_sorted[rank] = min(running, 1.0)
    q = np.empty(m)
    q[order] = q_sorted
    return q.tolist()


def block_bootstrap_indices(n, n_boot=5000, block_len=1, rng=None):
    """返回 (n_boot, n) 重采样索引。block_len=1 即 IID 原点 bootstrap。"""
    rng = rng or np.random.default_rng(SEED)
    out = np.empty((n_boot, n), dtype=int)
    if block_len <= 1:
        return rng.integers(0, n, size=(n_boot, n))
    for b in range(n_boot):
        idx = []
        while len(idx) < n:
            start = rng.integers(0, n)
            for k in range(block_len):
                idx.append((start + k) % n)
                if len(idx) == n:
                    break
        out[b] = idx[:n]
    return out


def wape_from_ae(ae, actual):
    return float(np.sum(ae) / np.sum(np.abs(actual)) * 100)


def boot_wape_diff(ae_a, ae_b, actual, n_boot=5000, block_len=1, seed=SEED):
    """WAPE_b - WAPE_a（百分点）的原点 bootstrap 分布。
    ae_*: 每原点企业层绝对误差；actual: 每原点实际企业流入。
    索引重采样后用“抽中原点的汇总 AE / 汇总实际”，与论文汇总 WAPE 口径一致。
    """
    ae_a = np.asarray(ae_a); ae_b = np.asarray(ae_b); ac = np.asarray(actual)
    n = len(ac)
    idx = block_bootstrap_indices(n, n_boot, block_len,
                                  np.random.default_rng(seed))
    da = ae_b[idx].sum(1) / np.abs(ac[idx]).sum(1) * 100 \
        - ae_a[idx].sum(1) / np.abs(ac[idx]).sum(1) * 100
    return da


def tost_wape(ae_a, ae_b, actual, delta_pp=(0.5, 1.0, 2.0),
              n_boot=5000, block_len=1, seed=SEED):
    """基于 bootstrap 的等价检验：ΔWAPE=B-A 的 90% CI 完全落入 [-δ,δ] 才判等价。
    同时返回点估计与 95% CI。δ 为研究者预设 WAPE 百分点界。"""
    d = boot_wape_diff(ae_a, ae_b, actual, n_boot, block_len, seed)
    lo90, hi90 = np.percentile(d, [5, 95])
    lo95, hi95 = np.percentile(d, [2.5, 97.5])
    est = wape_from_ae(ae_b, actual) - wape_from_ae(ae_a, actual)
    out = {"delta_point_pp": round(float(est), 4),
           "ci90": [round(float(lo90), 3), round(float(hi90), 3)],
           "ci95": [round(float(lo95), 3), round(float(hi95), 3)],
           "block_len": block_len, "n_boot": n_boot}
    for dl in delta_pp:
        equiv = bool(lo90 >= -dl and hi90 <= dl)
        # 双侧 TOST 近似 p：取离界更近一侧的尾部（bootstrap 比例）
        p_low = float(np.mean(d < -dl))
        p_high = float(np.mean(d > dl))
        out[f"equiv_within_{dl}pp"] = equiv
        out[f"tost_approx_p_{dl}pp"] = round(max(p_low, p_high), 4)
    return out


def mcs_range(ae_matrix, block_len=1, n_boot=2000, seed=SEED, alpha=0.10):
    """自实现 MCS 近似（range statistic + 块 bootstrap 分布）。
    ae_matrix: T×M 每模型每原点绝对损失。返回每轮淘汰后存活集合与 MCS p。
    注意：小样本、自实现，仅作探索性，未与 R MCS 包交叉验证。
    """
    L = np.asarray(ae_matrix, float)
    T, M0 = L.shape
    rng = np.random.default_rng(seed)
    bidx = block_bootstrap_indices(T, n_boot, block_len, rng)  # B,T
    alive = list(range(M0))
    trace = []
    eliminated_p = {}
    p_acc = 1.0
    while len(alive) >= 1:
        Ls = L[:, alive]
        m = Ls.shape[1]
        mean_obs = Ls.mean(0)
        dbar = mean_obs[:, None] - mean_obs[None, :]
        mb = Ls[bidx].mean(1)                    # B,m
        db = mb[:, :, None] - mb[:, None, :]     # B,m,m
        se = db.std(0, ddof=1)
        se_safe = np.where(se > 1e-9, se, np.nan)
        eye = np.eye(m, dtype=bool)
        T_obs = np.nanmax(np.abs(np.where(eye, np.nan, dbar / se_safe)))
        T_boot = np.nanmax(
            np.abs(np.where(eye[None], np.nan, (db - dbar) / se_safe[None])),
            axis=(1, 2))
        p_step = float(np.mean(T_boot >= T_obs))
        p_acc = max(p_acc, p_step)
        trace.append({"n_alive": m, "alive_local_idx": list(alive),
                      "T_range": round(float(T_obs), 3),
                      "p_step": round(p_step, 4),
                      "mcs_p_cum": round(p_acc, 4)})
        if p_step >= alpha or m == 1:
            break
        tmat = np.where(eye, -np.inf, dbar / se_safe)
        drop_local = int(np.argmax(np.nanmax(tmat, axis=1)))
        eliminated_p[alive[drop_local]] = round(p_acc, 4)
        alive.pop(drop_local)
    return {"survivors": alive, "eliminated_p": eliminated_p,
            "elimination_trace": trace, "alpha": alpha,
            "note": "self-implemented block-bootstrap range MCS approximation; "
                    "not cross-validated against R MCS package; very low power at T=8"}


# ----------------------------------------------------------------------
# P1：原点损失 -> DM / BH / 块自助 / TOST / MCS
# ----------------------------------------------------------------------
def analyze_p1():
    res = {}
    for freq, fn in [("monthly", "p1_month.json"), ("quarterly", "p1_quarter.json")]:
        d = json.load(open(f"{R10}/{fn}", encoding="utf-8"))
        fam_rows = []
        freq_out = {}
        for hk, h in [("h1", 1), ("h3", 3)]:
            for model, md in d[hk].items():
                recs = md.get("records")
                if not recs:
                    continue
                actual = np.array([r["actual0"] for r in recs])
                ae_base = np.array([r["ae_Base"] for r in recs])
                mout = {"n": len(recs), "wape": {}}
                for meth in ["BU", "OLS", "WLS", "MinT"]:
                    ae_m = np.array([r[f"ae_{meth}"] for r in recs])
                    stat, p, dbar = dm_abs(ae_base, ae_m, h=h)
                    mout["wape"][meth] = round(wape_from_ae(ae_m, actual), 3)
                    row = {"freq": freq, "h": h, "model": model, "method": meth,
                           "n": len(recs), "dm_stat": round(stat, 4),
                           "p_raw": round(p, 4), "mean_ae_diff": round(dbar, 2)}
                    fam_rows.append(row)
                    # 块自助（h>1 用 block=h；h=1 用 IID）
                    bl = 1 if h == 1 else h
                    bd = boot_wape_diff(ae_base, ae_m, actual,
                                        n_boot=3000, block_len=bl)
                    mout.setdefault("boot", {})[meth] = {
                        "delta_WAPE_m_minus_base_pp":
                            round(wape_from_ae(ae_m, actual)
                                  - wape_from_ae(ae_base, actual), 3),
                        "ci95": [round(float(np.percentile(bd, 2.5)), 3),
                                 round(float(np.percentile(bd, 97.5)), 3)],
                        "block_len": bl}
                # MCS（该模型下 5 个调和算子），月频样本足够时
                if freq == "monthly":
                    M = np.column_stack(
                        [np.array([r[f"ae_{m}"] for r in recs])
                         for m in METHODS])
                    mcs = mcs_range(M, block_len=(1 if h == 1 else h),
                                    n_boot=1500)
                    mout["mcs"] = {"survivor_methods":
                                   [METHODS[i] for i in mcs["survivors"]],
                                   "trace": mcs["elimination_trace"],
                                   "note": mcs["note"]}
                freq_out[f"{model}_{hk}"] = mout
        # BH/Holm 族
        def attach(rows, name):
            if not rows:
                return None
            ps = [r["p_raw"] for r in rows]
            qbh = bh_adjust(ps); qh = holm_adjust(ps)
            for r, a, b in zip(rows, qbh, qh):
                r["q_BH"] = round(a, 4); r["p_holm"] = round(b, 4)
            return {"family": name, "n_tests": len(rows),
                    "n_raw_lt_0.05": int(sum(p < .05 for p in ps)),
                    "n_BH_q_lt_0.05": int(sum(q < .05 for q in qbh)),
                    "n_holm_lt_0.05": int(sum(q < .05 for q in qh)),
                    "rows": rows}
        # 主族：学习模型 × h × {WLS,MinT}（Naive 恒等、BU/OLS 为退化对照，单列扩展族）
        main_rows = [r for r in fam_rows
                      if r["model"] in ("Ridge", "HistGB", "MLP")
                      and r["method"] in ("WLS", "MinT")]
        mint_rows = [r for r in fam_rows
                      if r["model"] in ("Ridge", "HistGB", "MLP")
                      and r["method"] == "MinT"]
        ext_rows = [r for r in fam_rows
                    if not (r["model"] in ("Ridge", "HistGB", "MLP")
                            and r["method"] in ("WLS", "MinT"))]
        res[freq] = {"by_model_h": freq_out,
                     "multiplicity_main_WLS_MinT": attach(main_rows,
                         "P1学习模型(Ridge/HistGB/MLP)×h{1,3}×{WLS,MinT}"),
                     "multiplicity_mint_only": attach(mint_rows,
                         "P1主假设单一算子MinT：学习模型×h{1,3}（6检验）"),
                     "multiplicity_extended": attach(ext_rows,
                         "P1其余算子(BU/OLS)与Naive等扩展族")}
    return res


# ----------------------------------------------------------------------
# P2：重跑 Ridge 8 原点导出企业层损失（口径复制自 work_r10/p2_models.py）
# ----------------------------------------------------------------------
def rerun_p2_ridge():
    sys.path.insert(0, BASE + "/work_final/reproduce_p2/recovered_src")
    import rebuild_a_data as AD
    AD.REAL = BASE + "/work_review/firm_A_panel.xlsx"
    import pandas as pd
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    df, X = AD.load_panel()
    AD.group_cols(X)
    months = df["月度序号"].values; proj = df["项目编号"].values
    tgt = df["_target"].values; C = df["_C"].values
    groups = df["所属项目群"].values
    Xv = X.values; COL = {c: i for i, c in enumerate(X.columns)}

    def align(v, m, p, h):
        lk = pd.DataFrame({"m": m, "p": p, "v": v}).set_index(["p", "m"])["v"]
        keys = list(zip(p, m + h))
        return np.nan_to_num(np.array([lk.get(k, np.nan) for k in keys]), nan=0.0)

    def run(gname, h, info_cut, future_c=False, lag_k=0):
        y_al = align(tgt, months, proj, h)
        cidx = [COL[c] for c in AD.GROUPS[gname]]
        tr = months <= info_cut - h
        pm = months == info_cut
        Xtr = Xv[tr][:, cidx].copy(); Xp = Xv[pm][:, cidx].copy()
        if lag_k > 0:
            # 固定目标月与视野 h，仅遮蔽最近 lag_k 期“动态滞后通道”的可得性：
            # 用再滞后 lag_k 期的值替换（列名含 lag/rollmean 的时变通道）。
            dyn = [j for j, c in enumerate(AD.GROUPS[gname])
                   if any(k in c for k in ("lag", "rollmean"))]
            # 简化且可复现：对动态列整体右移不可得，这里改为训练/预测特征统一
            # 截断到 info_cut-lag_k 可得版本由调用方在月份掩码实现（见 lag_cut）。
            raise NotImplementedError
        if future_c:
            cf = align(C, months, proj, h)
            Xtr = np.column_stack([Xtr, cf[tr]])
            Xp = np.column_stack([Xp, cf[pm]])
        sc = StandardScaler().fit(Xtr)
        mdl = Ridge(alpha=1.0)
        mdl.fit(sc.transform(Xtr), y_al[tr])
        pred = np.maximum(mdl.predict(sc.transform(Xp)), 0)
        pids = proj[pm]
        tm = months == info_cut + h
        amap = dict(zip(proj[tm], tgt[tm]))
        actual = np.array([amap.get(p, 0.0) for p in pids])
        return pred.sum(), actual.sum()

    out = {}
    for h in (1, 3):
        out[f"h{h}"] = {}
        for g, fc in [("G1", False), ("G2", False), ("G3", False),
                      ("G4", True)]:
            P, A = [], []
            for o in ORIG8:
                p, a = run(g, h, o, future_c=fc)
                P.append(p); A.append(a)
            P = np.array(P); A = np.array(A)
            ae = np.abs(A - P)
            out[f"h{h}"][g] = {"pred": P.tolist(), "actual": A.tolist(),
                               "ae": ae.tolist(),
                               "wape": round(wape_from_ae(ae, A), 3),
                               "mae": round(float(ae.mean()), 2)}
        # 推断：G3-G1、G4-G3
        for pair, (ka, kb) in {"G3-G1": ("G1", "G3"),
                               "G4-G3": ("G3", "G4")}.items():
            a = np.array(out[f"h{h}"][ka]["ae"])
            b = np.array(out[f"h{h}"][kb]["ae"])
            ac = np.array(out[f"h{h}"][ka]["actual"])
            ra = ac - np.array(out[f"h{h}"][ka]["pred"])
            rb = ac - np.array(out[f"h{h}"][kb]["pred"])
            stat, p = dm_p2(ra, rb, h=h)
            dbar = float(np.mean(a - b))
            bl = 1 if h == 1 else h
            boot = boot_wape_diff(a, b, ac, 5000, bl)
            tost = tost_wape(a, b, ac, (0.5, 1.0, 2.0), 5000, bl)
            out[f"h{h}"][pair] = {
                "dm_stat": round(stat, 4), "p_raw": round(p, 4),
                "mean_ae_diff": round(dbar, 2),
                "boot_delta_WAPE_ci95":
                    [round(float(np.percentile(boot, 2.5)), 3),
                     round(float(np.percentile(boot, 97.5)), 3)],
                "block_len": bl, "tost": tost}
        # MCS 于无泄露 G1/G2/G3
        M = np.column_stack([out[f"h{h}"][g]["ae"] for g in ("G1", "G2", "G3")])
        mcs = mcs_range(M, block_len=(1 if h == 1 else h), n_boot=2000)
        out[f"h{h}"]["mcs_G1G2G3"] = {
            "survivors": [["G1", "G2", "G3"][i] for i in mcs["survivors"]],
            "trace": mcs["elimination_trace"], "note": mcs["note"]}
    return out


def p2_bh_from_json():
    """从既有多模型结果收集 G3-G1 / G4-G3 名义 p，做 BH/Holm 扩展族。"""
    d = json.load(open(f"{R10}/p2_pred_results.json", encoding="utf-8"))
    rows = []
    for mn, md in d["models"].items():
        for hk in ("DM_h1", "DM_h3"):
            if hk in md:
                for cmp in ("G3-G1", "G4-G3"):
                    if cmp in md[hk]:
                        st, p = md[hk][cmp]
                        rows.append({"family": "p2_models_json", "model": mn,
                                     "h": 1 if hk == "DM_h1" else 3,
                                     "comparison": cmp, "dm_stat": st,
                                     "p_raw": p})
    ps = [r["p_raw"] for r in rows]
    if ps:
        for r, q, ho in zip(rows, bh_adjust(ps), holm_adjust(ps)):
            r["q_BH"] = round(q, 4); r["p_holm"] = round(ho, 4)
    return {"n_tests": len(rows),
            "n_raw_lt_0.05": int(sum(p < .05 for p in ps)),
            "n_BH_q_lt_0.05": int(sum(q < .05 for q in bh_adjust(ps))) if ps else 0,
            "rows": rows}


def main():
    out = {"seed": SEED, "orig8": ORIG8,
           "disclaimer": "小样本/重叠原点探索性推断；TOST界为预设敏感性阈值；"
                         "MCS为自实现近似；不得表述为强显著性或真实审批识别。"}
    print(">>> P1 原点损失推断 ...")
    out["P1"] = analyze_p1()
    print(">>> P2 Ridge 8原点重跑 ...")
    out["P2_ridge"] = rerun_p2_ridge()
    out["P2_BH_from_existing_json"] = p2_bh_from_json()
    with open(f"{R19}/inference_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # 控制台摘要
    print("\n===== P1 多重校正（主族 WLS/MinT）=====")
    for freq in ("monthly", "quarterly"):
        fam = out["P1"][freq]["multiplicity_main_WLS_MinT"]
        mint = out["P1"][freq]["multiplicity_mint_only"]
        print(f"[{freq}] WLS+MinT族 n={fam['n_tests']} raw<.05={fam['n_raw_lt_0.05']} "
              f"BH<.05={fam['n_BH_q_lt_0.05']} Holm<.05={fam['n_holm_lt_0.05']}")
        print(f"[{freq}] 仅MinT族 n={mint['n_tests']} raw<.05={mint['n_raw_lt_0.05']} "
              f"BH<.05={mint['n_BH_q_lt_0.05']} Holm<.05={mint['n_holm_lt_0.05']}")
        for r in fam["rows"]:
            print(f"   h{r['h']} {r['model']:7s} {r['method']:4s} "
                  f"DM={r['dm_stat']:+.3f} p={r['p_raw']:.4f} "
                  f"BHq={r['q_BH']:.4f} Holm={r['p_holm']:.4f}")
    print("\n===== P2 Ridge 8原点 =====")
    for hk in ("h1", "h3"):
        h = out["P2_ridge"][hk]
        print(f"[{hk}] WAPE G1/G2/G3/G4 =",
              [h[g]["wape"] for g in ("G1", "G2", "G3", "G4")])
        for cmp in ("G3-G1", "G4-G3"):
            c = h[cmp]
            print(f"   {cmp}: DM={c['dm_stat']:+.3f} p={c['p_raw']:.4f} "
                  f"boot95={c['boot_delta_WAPE_ci95']}")
            t = c["tost"]
            print(f"      Δ={t['delta_point_pp']}pp CI90={t['ci90']} "
                  f"等价0.5/1/2pp="
                  f"{t['equiv_within_0.5pp']}/{t['equiv_within_1.0pp']}/"
                  f"{t['equiv_within_2.0pp']}")
    print("\n===== P2 多模型 BH（既有JSON）=====")
    b = out["P2_BH_from_existing_json"]
    print(f"n={b['n_tests']} raw<.05={b['n_raw_lt_0.05']} BH<.05={b['n_BH_q_lt_0.05']}")
    print("SAVED", f"{R19}/inference_results.json")


if __name__ == "__main__":
    main()
