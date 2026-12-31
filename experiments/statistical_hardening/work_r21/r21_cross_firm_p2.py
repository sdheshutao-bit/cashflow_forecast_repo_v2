# -*- coding: utf-8 -*-
"""r21 跨经营主体复现（第一批，不依赖 R_t 到账/结算口径判定）。

主体：ENT-001（A，锁定金额面板 work_review/firm_A_panel.xlsx）
      ENT-002/003/004（用户 2026-12-31 确认为真实脱敏的对标面板）。
内容：
  1) 规模/账期/四类时间戳/发布滞后/企业层勾稽描述；
  2) P2 Ridge 同口径 8 原点 h=1/h=3 的 G1/G2/G3/G4、DM、块自助 CI、TOST、MCS。
特征工程、原点、DM(HAC/Harvey)、bootstrap、TOST 全部复用 work_r19/r19_infer.py，
不改动 r10/r19 任何输入与历史结果。

边界：企业层独立单位仅 4 个；21600/6480 行为项目-月嵌套，不是同等独立样本；
8 个滚动原点高度重叠，所有 p/CI/等价判定为探索性；G4 为受控前视反事实，非可达精度。
变更/版本字段为空，本脚本不产生变更事件结论。
"""
import sys, json, hashlib, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

BASE = "${CASHFLOW_ROOT}"
ATT = "${HOME}/.doubao/agent_mode/workspace/.sessions/${CASHFLOW_SESSION}/attachments"
sys.path.insert(0, BASE + "/work_r19")
import r19_infer as R  # noqa: E402

ORIG8 = R.ORIG8
OUT = BASE + "/work_r21"

FIRMS = [
    {"code": "ENT-001", "label": "A",
     "pred_file": BASE + "/work_review/firm_A_panel.xlsx",
     "s4": "4_项目级月度明细面板(6480行)", "s2": "2_60个项目台账与合同参数",
     "ts_file": ATT + "/firm_A_timestamps_v4.xlsx",
     "ts_s3": "3_企业层月度汇总(108个月)"},
    {"code": "ENT-002", "label": "B2",
     "pred_file": ATT + "/firms_BCD_panel.xlsx",
     "s4": "4_项目级月度明细面板(21600行)", "s2": "2_180个项目台账与合同参数",
     "ts_file": ATT + "/firms_BCD_panel.xlsx",
     "ts_s3": "3_企业层月度汇总(360行)"},
    {"code": "ENT-003", "label": "B3",
     "pred_file": ATT + "/firms_BCD_panel.xlsx",
     "s4": "4_项目级月度明细面板(21600行)", "s2": "2_180个项目台账与合同参数",
     "ts_file": ATT + "/firms_BCD_panel.xlsx",
     "ts_s3": "3_企业层月度汇总(360行)"},
    {"code": "ENT-004", "label": "B4",
     "pred_file": ATT + "/firms_BCD_panel.xlsx",
     "s4": "4_项目级月度明细面板(21600行)", "s2": "2_180个项目台账与合同参数",
     "ts_file": ATT + "/firms_BCD_panel.xlsx",
     "ts_s3": "3_企业层月度汇总(360行)"},
]


def md5(path):
    try:
        h = hashlib.md5()
        with open(path, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
        return h.hexdigest()
    except Exception as e:
        return f"ERR:{e}"


def load_firm_features(path, s4, s2, code):
    """逐字复刻 work_final/reproduce_p2/recovered_src/rebuild_a_data.load_panel，
    但支持 sheet 名、企业过滤与跨企业重复项目编号（过滤后编号唯一）。"""
    df = pd.read_excel(path, sheet_name=s4)
    if "企业编码" in df.columns and df["企业编码"].nunique() > 1:
        df = df[df["企业编码"] == code].copy()
    led = pd.read_excel(path, sheet_name=s2)
    if "企业编码" in led.columns and led["企业编码"].nunique() > 1:
        led = led[led["企业编码"] == code].copy()
    df = df.sort_values(["项目编号", "月度序号"]).reset_index(drop=True)
    keep = ["项目编号", "预付款比例", "进度款支付比例", "质保金比例",
            "合同约定支付滞后期_月"]
    led = led[[c for c in keep if c in led.columns]]
    df = df.merge(led, on="项目编号", how="left")

    O = df["实际产值_万元"].values
    NCF = df["月度净现金流_万元"].values
    C = df["计划基线回款C_t_万元"].values
    D = df["回款偏差D_t_万元"].values
    E = pd.to_numeric(df["归一化基数E_t_万元"], errors="coerce").values
    Rv = df["实际经营流入R_t_万元"].values

    feats = {}
    for name, v in [("R", Rv), ("O", O), ("NCF", NCF)]:
        s = pd.Series(v, index=df.index)
        gs = s.groupby(df["项目编号"])
        for k in range(1, 4):
            feats[f"{name}_lag{k}"] = gs.shift(k).values
        feats[f"{name}_rollmean3"] = gs.shift(1).rolling(3).mean().values
    E_safe = np.where(np.abs(E) > 1e-9, E, np.nan)
    c0 = pd.to_numeric(df["合同金额_万元"], errors="coerce").values / E_safe
    feats["C0_norm"] = np.nan_to_num(c0, nan=0.0, posinf=0.0, neginf=0.0)
    feats["prepay"] = df["预付款比例"].values
    feats["prog"] = df["进度款支付比例"].values
    feats["warr"] = df["质保金比例"].values
    feats["lagpay"] = df["合同约定支付滞后期_月"].values

    cs = pd.Series(C, index=df.index).groupby(df["项目编号"])
    ds = pd.Series(D, index=df.index).groupby(df["项目编号"])
    feats["C_lag0"] = C
    feats["C_lag1"] = cs.shift(1).values
    feats["D_rollmean3"] = ds.shift(1).rolling(3).mean().values
    feats["month"] = df["月度序号"].values

    X = pd.DataFrame(feats).fillna(0.0)
    gh = pd.get_dummies(df["所属项目群"], prefix="grp").astype(float)
    X = pd.concat([X, gh], axis=1).fillna(0.0)

    groups = {
        "G1": ["R_lag1", "R_lag2", "R_lag3", "R_rollmean3",
               "O_lag1", "O_lag2", "O_lag3", "O_rollmean3",
               "NCF_lag1", "NCF_lag2", "NCF_lag3", "NCF_rollmean3", "month"],
    }
    static = ["C0_norm", "prepay", "prog", "warr", "lagpay"]
    dyn = ["C_lag0", "C_lag1", "D_rollmean3"]
    grp = [c for c in X.columns if c.startswith("grp_")]
    groups["G2"] = groups["G1"] + static + grp
    groups["G3"] = groups["G1"] + static + dyn + grp
    groups["G4"] = groups["G3"]
    df["_target"] = Rv
    df["_C"] = C
    return df, X, groups


def align_vec(v, months, proj, h):
    lk = pd.DataFrame({"m": months, "p": proj, "v": v}).set_index(["p", "m"])["v"]
    keys = list(zip(proj, months + h))
    return np.nan_to_num(np.array([lk.get(k, np.nan) for k in keys]), nan=0.0)


def run_origin(df, X, groups, gname, h, cut, future_c=False):
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    months = df["月度序号"].values
    proj = df["项目编号"].values
    tgt = df["_target"].values
    C = df["_C"].values
    Xv = X.values
    col = {c: i for i, c in enumerate(X.columns)}
    cidx = [col[c] for c in groups[gname] if c in col]

    y_al = align_vec(tgt, months, proj, h)
    tr = months <= cut - h
    pm = months == cut
    Xtr = Xv[tr][:, cidx].copy()
    Xp = Xv[pm][:, cidx].copy()
    if future_c:
        cf = align_vec(C, months, proj, h)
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
    return pred.sum(), actual.sum()


def run_p2_for_firm(code, path, s4, s2, n_boot=5000):
    df, X, groups = load_firm_features(path, s4, s2, code)
    res = {"n_rows": int(len(df)), "n_projects": int(df["项目编号"].nunique()),
           "months": [int(df["月度序号"].min()), int(df["月度序号"].max())],
           "groups": sorted(df["所属项目群"].dropna().unique().tolist())}
    for h in (1, 3):
        hk = f"h{h}"
        bl = 1 if h == 1 else h
        block = {}
        series = {}
        for g, fc in [("G1", False), ("G2", False), ("G3", False), ("G4", True)]:
            P, A = [], []
            for o in ORIG8:
                p, a = run_origin(df, X, groups, g, h, o, future_c=fc)
                P.append(p); A.append(a)
            P = np.array(P); A = np.array(A)
            ae = np.abs(A - P)
            series[g] = {"pred": P.tolist(), "actual": A.tolist(), "ae": ae.tolist()}
            block[g] = {"wape": round(R.wape_from_ae(ae, A), 3),
                         "mae": round(float(ae.mean()), 2)}
        for pair, (ka, kb) in {"G3-G1": ("G1", "G3"),
                               "G4-G3": ("G3", "G4")}.items():
            a = np.array(series[ka]["ae"]); b = np.array(series[kb]["ae"])
            ac = np.array(series[ka]["actual"])
            ra = ac - np.array(series[ka]["pred"])
            rb = ac - np.array(series[kb]["pred"])
            st, p = R.dm_p2(ra, rb, h=h)
            boot = R.boot_wape_diff(a, b, ac, n_boot, bl)
            tost = R.tost_wape(a, b, ac, (0.5, 1.0, 2.0), n_boot, bl)
            block[pair] = {
                "dm_stat": round(st, 4), "p_raw": round(p, 4),
                "boot_ci95": [round(float(np.percentile(boot, 2.5)), 3),
                              round(float(np.percentile(boot, 97.5)), 3)],
                "block_len": bl, "tost": tost}
        try:
            M = np.column_stack([np.array(series[g]["ae"]) for g in ("G1", "G2", "G3")])
            mcs = R.mcs_range(M, block_len=bl, n_boot=2000)
            block["mcs_G1G2G3"] = {"survivors": [["G1", "G2", "G3"][i]
                                                 for i in mcs["survivors"]],
                                   "note": mcs.get("note", "自实现近似，未交叉验证")}
        except Exception as e:
            block["mcs_G1G2G3"] = {"error": str(e)}
        res[hk] = block
    return res


def descriptive(f):
    code, path, s4, s2, s3 = f["code"], f["ts_file"], f["s4"], f["s2"], f["ts_s3"]
    d = pd.read_excel(path, sheet_name=s4)
    if "企业编码" in d.columns and d["企业编码"].nunique() > 1:
        d = d[d["企业编码"] == code]
    led = pd.read_excel(path, sheet_name=s2)
    if "企业编码" in led.columns and led["企业编码"].nunique() > 1:
        led = led[led["企业编码"] == code]
    out = {"n_projects": int(d["项目编号"].nunique()),
           "n_rows": int(len(d)),
           "groups": d["所属项目群"].value_counts().to_dict()}
    Rv = pd.to_numeric(d["实际经营流入R_t_万元"], errors="coerce")
    out["R_total_wan"] = round(float(Rv.sum()), 1)
    out["R_month_mean_wan"] = round(float(Rv.mean()), 1)
    out["contract_mean_wan"] = round(float(pd.to_numeric(
        led["合同金额_万元"], errors="coerce").mean()), 1)
    if "合同约定支付滞后期_月" in led:
        out["pay_lag_months"] = {str(k): int(v) for k, v in
                                 led["合同约定支付滞后期_月"].value_counts().sort_index().items()}
    tcols = {"apply": "真实申请时间戳", "approve": "批复时间戳",
             "post": "入账时间戳", "publish": "发布时间戳"}
    if all(c in d.columns for c in tcols.values()):
        T = {k: pd.to_datetime(d[v], errors="coerce") for k, v in tcols.items()}
        def med_days(x):
            return round(float(x.dt.total_seconds().median() / 86400), 1)
        out["lag_median_days"] = {
            "apply_approve": med_days(T["approve"] - T["apply"]),
            "approve_post": med_days(T["post"] - T["approve"]),
            "post_publish": med_days(T["publish"] - T["post"]),
            "apply_publish": med_days(T["publish"] - T["apply"])}
        biz = pd.to_datetime(d["月份"], errors="coerce")
        if biz.isna().all():
            biz = pd.Timestamp("2017-01-01") + pd.to_timedelta(
                pd.to_numeric(d["月度序号"]) - 1, unit="D")
            biz = biz.values.astype("datetime64[M]")
        md = (T["publish"].dt.year - biz.dt.year) * 12 + \
             (T["publish"].dt.month - biz.dt.month)
        out["publish_month_offset"] = {str(k): int(v) for k, v in
                                      md.value_counts().sort_index().items()}
    if "累计合同变更次数" in d:
        out["change_events"] = int((pd.to_numeric(
            d["累计合同变更次数"], errors="coerce").fillna(0) > 0).sum())
    # 企业层勾稽
    try:
        s3 = pd.read_excel(path, sheet_name=s3)
        if "企业编码" in s3.columns and s3["企业编码"].nunique() > 1:
            s3 = s3[s3["企业编码"] == code]
        agg = d.groupby("月度序号")["实际经营流入R_t_万元"].sum()
        cmp = s3.set_index("月度序号")["实际经营流入R_t_万元"]
        j = pd.concat([agg.rename("det"), cmp.rename("ent")], axis=1).dropna()
        out["reconcile_max_absdiff_wan"] = round(float((j["det"] - j["ent"]).abs().max()), 4)
    except Exception as e:
        out["reconcile_error"] = str(e)[:120]
    return out


def main():
    result = {"seed": R.SEED, "orig8": ORIG8, "delta_pp": [0.5, 1.0, 2.0],
              "note": "4主体；项目-月嵌套非独立样本；8重叠原点探索性；G4受控前视反事实。",
              "files": {}, "descriptive": {}, "p2_ridge": {}}
    for f in FIRMS:
        result["files"][f["code"]] = {"pred_md5": md5(f["pred_file"]),
                                      "ts_md5": md5(f["ts_file"])}
        print(">>> 描述", f["code"], flush=True)
        try:
            result["descriptive"][f["code"]] = descriptive(f)
        except Exception as e:
            result["descriptive"][f["code"]] = {"error": repr(e)}
        print(">>> P2 Ridge", f["code"], flush=True)
        try:
            result["p2_ridge"][f["code"]] = run_p2_for_firm(
                f["code"], f["pred_file"], f["s4"], f["s2"])
            h1 = result["p2_ridge"][f["code"]]["h1"]
            print("   h1 G1/G2/G3/G4 =", [h1[g]["wape"] for g in ("G1", "G2", "G3", "G4")],
                  " G3-G1 Δ=", h1["G3-G1"]["tost"]["delta_point_pp"],
                  " CI90=", h1["G3-G1"]["tost"]["ci90"], flush=True)
        except Exception as e:
            import traceback
            result["p2_ridge"][f["code"]] = {"error": repr(e),
                                             "tb": traceback.format_exc()[-800:]}
            print("   ERROR", repr(e), flush=True)
    with open(OUT + "/cross_firm_p2.json", "w", encoding="utf-8") as fp:
        json.dump(result, fp, ensure_ascii=False, indent=1)
    print("SAVED", OUT + "/cross_firm_p2.json")


if __name__ == "__main__":
    main()
