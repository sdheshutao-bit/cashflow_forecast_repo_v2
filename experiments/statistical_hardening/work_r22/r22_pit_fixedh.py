# -*- coding: utf-8 -*-
"""r22 严格发布日 PIT 与固定 h 信息截止实验（独立敏感性批次，不替换 r19/r21 主表）。

用户口径（2026-12-31）：
- R_t = 现金到账月（入账时间戳）；入账->发布约 2 天为披露加工；批复->入账为正常账期，不是泄露。
- 严格 PIT：站在评估原点 asof（业务月 cut 的月末），训练特征与训练标签都只能使用
  “发布时间戳 <= asof”的单元格；计划基线 C 与静态合同条款视为事前可得（四家版本恒 V1.0、
  无独立变更签证台账），不随发布掩码；D=R-C 为实际派生，随 R 掩码。

实验对照（同一名义原点 ORIG8、同一 h=1/3）：
- naive   : 复刻 r10/r19/r21 的“到账月 + 滞后”协议（tr: 业务月 <= cut-h，shift 特征），
            作为桥接，必须复现 cross_firm_p2.json 的 A/B/C/D 数字。
- pit_k0  : 真实发布日 PIT；特征按 publish<=asof 掩码，训练标签 R_{m+h} 也须已发布。
- pit_k1/k2: 受控披露延迟压力情景（有效发布日整体后移 1/2 个自然月），仅点估计剂量曲线，
            不做推断；不是观测到的审批/披露时长，是反事实敏感性。

“信息提前 vs 预测视野”的识别边界（如实写入报告）：
- 同一 h、同一 cut 下 naive->pit 的差异，是发布时滞造成的可得性修正（naive 提前使用了
  尚未发布的最近实际值）；h=1 vs h=3 是预测视野/目标聚合难度差异。
- 发布滞后（+1~+3 月）与视野 h 以同一月度尺度变化，无法在单条时间轴上完全正交；
  k=0/1/2 剂量是固定名义视野下改变信息集的受控反事实，用于给出边际曲线，不声称因果。
- G4 注入目标月 C_{cut+h} 仍仅作“完美未来合同特征”的受控前视反事实/阳性对照，非可达精度；
  若 C 被论证为合同期初全量排程，则其性质是“未来计划信息”而非发布泄露，结论措辞保持谨慎。

边界：独立经营主体仅 4 个；项目-月为嵌套重复；8 个重叠原点、h>1 误差相关；
所有 CI/p/等价检验为探索性。跑不出（发布缺失、原点不足、阶数不足）一律输出 NA/原因，不造数。
"""
import sys, json, argparse, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

BASE = "${CASHFLOW_ROOT}"
ATT = "${HOME}/.doubao/agent_mode/workspace/.sessions/${CASHFLOW_SESSION}/attachments"
sys.path.insert(0, BASE + "/work_r19")
sys.path.insert(0, BASE + "/work_r21")
import r19_infer as R          # noqa: E402
import r21_cross_firm_p2 as P2  # noqa: E402

ORIG8 = R.ORIG8
OUT = BASE + "/work_r22"
PUB = "发布时间戳"
BIZ = "月份"

# code -> (金额/特征文件, sheet4, sheet2, 发布时间戳来源)
FIRMS = {
    "ENT-001": {
        "label": "A",
        "pred_file": BASE + "/work_review/firm_A_panel.xlsx",
        "s4": "4_项目级月度明细面板(6480行)", "s2": "2_60个项目台账与合同参数",
        "pub_file": ATT + "/firm_A_timestamps_v4.xlsx",
    },
    "ENT-002": {
        "label": "B",
        "pred_file": ATT + "/firms_BCD_panel.xlsx",
        "s4": "4_项目级月度明细面板(21600行)", "s2": "2_180个项目台账与合同参数",
        "pub_file": None,
    },
    "ENT-003": {
        "label": "C",
        "pred_file": ATT + "/firms_BCD_panel.xlsx",
        "s4": "4_项目级月度明细面板(21600行)", "s2": "2_180个项目台账与合同参数",
        "pub_file": None,
    },
    "ENT-004": {
        "label": "D",
        "pred_file": ATT + "/firms_BCD_panel.xlsx",
        "s4": "4_项目级月度明细面板(21600行)", "s2": "2_180个项目台账与合同参数",
        "pub_file": None,
    },
}

ACTUAL_SRC = {"R": "实际经营流入R_t_万元", "O": "实际产值_万元",
              "NCF": "月度净现金流_万元", "D": "回款偏差D_t_万元"}
STATIC_MAP = [("预付款比例", "prepay"), ("进度款支付比例", "prog"),
              ("质保金比例", "warr"), ("合同约定支付滞后期_月", "lagpay")]


def load_firm(code):
    cfg = FIRMS[code]
    df, X_naive, groups = P2.load_firm_features(
        cfg["pred_file"], cfg["s4"], cfg["s2"], code)
    if cfg["pub_file"] is not None:
        ts = pd.read_excel(cfg["pub_file"], sheet_name=cfg["s4"])
        if "企业编码" in ts.columns and ts["企业编码"].nunique() > 1:
            ts = ts[ts["企业编码"] == code]
        pmap = dict(zip(list(zip(ts["项目编号"], ts["月度序号"])),
                        pd.to_datetime(ts[PUB], errors="coerce")))
        df["_pub"] = [pmap[(p, m)] for p, m in zip(df["项目编号"], df["月度序号"])]
    else:
        df["_pub"] = pd.to_datetime(df[PUB], errors="coerce").values
    df["_biz"] = pd.to_datetime(df[BIZ], errors="coerce")
    if df["_biz"].isna().all():
        df["_biz"] = pd.Timestamp("2017-01-01") + pd.to_timedelta(
            pd.to_numeric(df["月度序号"]) - 1, unit="D")
    return df, X_naive, groups


def build_masked_X(df, avail):
    """与 r21.load_firm_features 同列同序，仅把实际派生单元格在不可发布时置 NaN。

    返回 fillna(0) 后的 X 与 fillna 前每行 NaN 数（用于缺失诊断）。
    计划 C / 静态条款 / 月份 / 群哑变量不掩码。
    """
    d = df
    feats = {}

    def actual_series(name):
        v = pd.to_numeric(d[ACTUAL_SRC[name]], errors="coerce").astype(float).values.copy()
        v[~avail] = np.nan
        return pd.Series(v, index=d.index)

    for name in ("R", "O", "NCF"):
        s = actual_series(name)
        gs = s.groupby(d["项目编号"])
        for k in range(1, 4):
            feats[f"{name}_lag{k}"] = gs.shift(k).values
        feats[f"{name}_rollmean3"] = gs.shift(1).rolling(3).mean().values

    E = pd.to_numeric(d["归一化基数E_t_万元"], errors="coerce").values
    E_safe = np.where(np.abs(E) > 1e-9, E, np.nan)
    c0 = pd.to_numeric(d["合同金额_万元"], errors="coerce").values / E_safe
    feats["C0_norm"] = np.nan_to_num(c0, nan=0.0, posinf=0.0, neginf=0.0)
    for src, dst in STATIC_MAP:
        feats[dst] = d[src].values if src in d.columns else 0.0

    C = pd.to_numeric(d["计划基线回款C_t_万元"], errors="coerce").values
    ds = actual_series("D").groupby(d["项目编号"])
    cs = pd.Series(C, index=d.index).groupby(d["项目编号"])
    feats["C_lag0"] = C
    feats["C_lag1"] = cs.shift(1).values
    feats["D_rollmean3"] = ds.shift(1).rolling(3).mean().values
    feats["month"] = d["月度序号"].values

    X = pd.DataFrame(feats)
    gh = pd.get_dummies(d["所属项目群"], prefix="grp").astype(float)
    X = pd.concat([X, gh], axis=1)
    nan_per_row = X.isna().sum(axis=1)
    X = X.fillna(0.0)
    return X, nan_per_row


def month_end(df, cut):
    sel = df.loc[df["月度序号"] == cut, "_biz"]
    d0 = sel.iloc[0]
    return (d0 + pd.offsets.MonthEnd(0)).normalize()


def align_map(keys_src, vals):
    return dict(zip(keys_src, vals))


def run_origin(df, X, groups, g, h, cut, asof, pub_eff, pit, future_c=False):
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    months = df["月度序号"].values
    proj = df["项目编号"].values
    tgt = pd.to_numeric(df["实际经营流入R_t_万元"], errors="coerce").fillna(0.0).values
    C = pd.to_numeric(df["计划基线回款C_t_万元"], errors="coerce").fillna(0.0).values
    pub = pd.to_datetime(pub_eff).values
    Xv = X.values
    col = {c: i for i, c in enumerate(X.columns)}
    cidx = [col[c] for c in groups[g] if c in col]

    # 目标月对齐（与 r21.align_vec 相同：找不到记 0）
    lk = pd.DataFrame({"m": months, "p": proj, "v": tgt}).set_index(["p", "m"])["v"]

    def align_target(vals, dh):
        s = pd.Series(vals, index=df.index)
        mp = dict(zip(list(zip(proj, months)), s.values))
        return np.array([mp.get((p, m + dh), 0.0) for p, m in zip(proj, months)])

    y_al = align_target(tgt, h)
    tr = months <= cut - h

    n_label_drop = 0
    if pit:
        # 训练标签 y=R_{m+h} 必须在 asof 前发布
        pubmap = dict(zip(list(zip(proj, months)), pub))
        lab_ok = np.array([pubmap.get((p, m + h), pd.NaT) <= np.datetime64(asof)
                           for p, m in zip(proj, months)])
        before = int(tr.sum())
        tr = tr & lab_ok
        n_label_drop = before - int(tr.sum())

    pm = months == cut
    Xtr = Xv[tr][:, cidx].copy()
    Xp = Xv[pm][:, cidx].copy()
    if future_c:
        cf = align_target(C, h)
        Xtr = np.column_stack([Xtr, cf[tr]])
        Xp = np.column_stack([Xp, cf[pm]])

    sc = StandardScaler().fit(Xtr)
    mdl = Ridge(alpha=1.0)
    mdl.fit(sc.transform(Xtr), y_al[tr])
    pred = np.maximum(mdl.predict(sc.transform(Xp)), 0)

    pids = proj[pm]
    tm = months == cut + h
    amap = dict(zip(proj[tm], tgt[tm]))
    actual = np.array([amap.get(p, 0.0) for p in pids])

    diag = {"n_train": int(tr.sum()), "n_label_drop": int(n_label_drop),
            "n_pred_rows": int(pm.sum())}
    return pred.sum(), actual.sum(), diag


def eval_mode(df, X_for, groups, h, cuts, pit, pub_eff=None, asofs=None,
              n_boot=5000, infer=True):
    """返回 G1/G2/G3(/G4) 企业层序列、指标与（可选）推断。"""
    block_len = 1 if h == 1 else h
    series, diags = {}, []
    use_pub = pub_eff if pub_eff is not None else df["_pub"].values
    for g, fc in [("G1", False), ("G2", False), ("G3", False), ("G4", True)]:
        P, A = [], []
        for cut in cuts:
            asof = asofs[cut]
            Xuse = X_for[cut] if isinstance(X_for, dict) else X_for
            p, a, dg = run_origin(df, Xuse, groups, g, h, cut, asof,
                                  use_pub, pit, future_c=fc)
            P.append(p); A.append(a)
            if g == "G1":
                diags.append(dg)
        P = np.array(P); A = np.array(A)
        ae = np.abs(A - P)
        series[g] = {"pred": [round(float(x), 2) for x in P],
                     "actual": [round(float(x), 2) for x in A],
                     "wape": round(R.wape_from_ae(ae, A), 3),
                     "mae": round(float(ae.mean()), 2)}

    out = {"models": series, "diag": {
        "n_train": [d["n_train"] for d in diags],
        "n_label_drop": [d["n_label_drop"] for d in diags]}}

    if infer:
        for pair, (ka, kb) in {"G3-G1": ("G1", "G3"),
                               "G4-G3": ("G3", "G4")}.items():
            a = np.abs(np.array(series[ka]["pred"]) - np.array(series[ka]["actual"]))
            b = np.abs(np.array(series[kb]["pred"]) - np.array(series[kb]["actual"]))
            ac = np.array(series[ka]["actual"])
            ra = ac - np.array(series[ka]["pred"])
            rb = ac - np.array(series[kb]["pred"])
            st, p = R.dm_p2(ra, rb, h=h)
            boot = R.boot_wape_diff(a, b, ac, n_boot, block_len)
            tost = R.tost_wape(a, b, ac, (0.5, 1.0, 2.0), n_boot, block_len)
            out[pair] = {
                "dm_stat": round(st, 4), "p_raw": round(p, 4),
                "boot_ci95": [round(float(np.percentile(boot, 2.5)), 3),
                              round(float(np.percentile(boot, 97.5)), 3)],
                "tost_delta_pp": tost.get("delta_point_pp"),
                "tost_ci90": tost.get("ci90"),
                "tost_equiv_1pp": bool(tost.get("equiv", {}).get(1.0, False))
                if isinstance(tost.get("equiv"), dict) else None}
    return out


def firm_diag(df, cuts, asofs, pub_eff):
    """每个原点：cut 月末可见最新业务月相对 cut 的滞后、cut 标签发布比例、预测行NaN。"""
    months = df["月度序号"].values
    proj = df["项目编号"].values
    biz = df["_biz"]
    out = []
    pub = pd.to_datetime(pub_eff)
    for cut in cuts:
        asof = asofs[cut]
        avail = (pub <= asof).values
        # 每项目最新可见业务月
        tmp = pd.DataFrame({"p": proj, "m": months, "ok": avail})
        latest = tmp[tmp.ok].groupby("p")["m"].max()
        lag = cut - latest.median()
        cut_lab = (pub[months == cut] <= asof).mean()
        lag1_lab = (pub[months == cut - 1] <= asof).mean()
        Xm, nanrow = build_masked_X(df, avail)
        pm = months == cut
        out.append({"cut": int(cut), "asof": str(asof.date()),
                    "latest_visible_month_lag_median": float(lag),
                    "frac_cut_label_published": round(float(cut_lab), 3),
                    "frac_cutminus1_published": round(float(lag1_lab), 3),
                    "pred_row_nan_mean": round(float(nanrow[pm].mean()), 2)})
    return out


def run_firm(code, n_boot=5000, doses=(0, 1, 2)):
    df, X_naive, groups = load_firm(code)
    # 掩码全放行时必须与 r21 特征同列同值（防漂移）
    X_all, _ = build_masked_X(df, np.ones(len(df), bool))
    assert list(X_all.columns) == list(X_naive.columns), "特征列与r21不一致"
    if not np.allclose(X_all.values, X_naive.values, atol=1e-8, equal_nan=True):
        raise AssertionError("全放行掩码特征值与r21不一致")

    cuts = [o for o in ORIG8 if o + 3 <= int(df["月度序号"].max())]
    asofs = {c: month_end(df, c) for c in cuts}
    pub0 = pd.to_datetime(df["_pub"])

    res = {"label": FIRMS[code]["label"], "n_rows": int(len(df)),
           "months": [int(df["月度序号"].min()), int(df["月度序号"].max())],
           "cuts": cuts, "asof_rule": "业务月cut的月末；publish<=asof；标签同过滤",
           "h": {}}
    for h in (1, 3):
        hk = f"h{h}"
        # naive：r21 协议（asof 仅占位，pit=False 不使用发布）
        naive = eval_mode(df, X_naive, groups, h, cuts, pit=False,
                          asofs=asofs, n_boot=n_boot, infer=True)
        block = {"naive": naive}

        # 真实 PIT k=0（完整推断）
        Xk = {}
        for c in cuts:
            avail = (pub0 <= asofs[c]).values
            Xk[c], _ = build_masked_X(df, avail)
        block["pit_k0"] = eval_mode(
            df, Xk, groups, h, cuts, pit=True, pub_eff=pub0,
            asofs=asofs, n_boot=n_boot, infer=True)

        # 披露延迟剂量 k=1,2（仅点估计）
        for k in doses:
            if k == 0:
                continue
            pubk = pub0 + pd.DateOffset(months=k)
            Xkk = {}
            for c in cuts:
                avail = (pubk <= asofs[c]).values
                Xkk[c], _ = build_masked_X(df, avail)
            block[f"pit_k{k}"] = eval_mode(
                df, Xkk, groups, h, cuts, pit=True, pub_eff=pubk,
                asofs=asofs, infer=False)

        block["availability"] = firm_diag(df, cuts, asofs, pub0)
        res["h"][hk] = block
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--firms", default="ENT-001")
    ap.add_argument("--boot", type=int, default=5000)
    args = ap.parse_args()
    codes = list(FIRMS) if args.firms == "all" else args.firms.split(",")
    out = {"seed": R.SEED, "orig8": ORIG8,
           "note": "严格发布日PIT独立敏感性；naive为到账月协议桥接；k为披露延迟受控剂量；"
                   "8重叠原点/4主体/嵌套面板，推断探索性；G4为前视反事实。",
           "firms": {}}
    for code in codes:
        print(">>> PIT", code, flush=True)
        try:
            out["firms"][code] = run_firm(code, n_boot=args.boot)
            for hk in ("h1", "h3"):
                b = out["firms"][code]["h"][hk]
                print(f"  {hk} naive G1/G3/G4=",
                      [b["naive"]["models"][g]["wape"] for g in ("G1", "G3", "G4")],
                      " pit0=",
                      [b["pit_k0"]["models"][g]["wape"] for g in ("G1", "G3", "G4")],
                      flush=True)
        except Exception as e:
            import traceback
            out["firms"][code] = {"error": repr(e), "tb": traceback.format_exc()[-1200:]}
            print("ERROR", repr(e), flush=True)
    tag = args.firms.replace(",", "_") if args.firms != "all" else "all"
    path = f"{OUT}/pit_fixedh_{tag}.json"
    with open(path, "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)
    print("SAVED", path)


if __name__ == "__main__":
    main()
