# -*- coding: utf-8 -*-
"""r22 严格 PIT 的 walk-forward + LOCF 修正版（主敏感性口径）。

为什么另起脚本：r22_pit_fixedh.py 第一版把“未发布滞后”直接 fillna(0)，且训练特征统一按
最终 cut 掩码，存在 (a) 把未披露误当零流入、(b) 历史训练输入相对其决策时点偏乐观两个问题；
其 k=1/2 剂量 WAPE 飙升主要是缺失编码假象，不作为披露弹性结论。

本版口径：
- 对每个决策业务月 m（walk-forward），asof=m 月末；仅用 发布时间戳<=asof 的实际单元格，
  对 R/O/NCF/D 沿业务月做 LOCF 前向填充，再按 r21 同定义计算 lag1-3/rollmean3，
  覆盖到与 r21 同列同序的特征矩阵；计划 C、静态条款、month、群哑变量保持 r21 原值
  （C 为事前合同基线，四家版本恒 V1.0）。
- 训练标签 y=R_{m+h} 仅在“最终评估原点 cut”时点已发布才保留（站在 cut 训练，标签用已观测真值）；
  评估特征行取 X_pit 的 cut 快照；预测目标为未来 cut+h 真值（评估用，不受发布限制）。
- 剂量 k：有效发布日整体后移 k 个自然月（k=0 真实发布；k=1/2 受控更慢披露压力情景），
  特征 LOCF 与标签过滤使用同一 pub_eff；仅点估计，不声称是观测时长或因果弹性。
- naive=r21 到账月协议，必须复现 cross_firm_p2.json（A 48.864/49.165/5.629 等）。

边界：4 主体、项目-月嵌套、8 重叠原点、h>1 误差相关；推断探索性；G4 为受控前视反事实。
"""
import sys, json, argparse, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

BASE = "${CASHFLOW_ROOT}"
sys.path.insert(0, BASE + "/work_r19")
sys.path.insert(0, BASE + "/work_r21")
sys.path.insert(0, BASE + "/work_r22")
import r19_infer as R           # noqa: E402
import r22_pit_fixedh as M     # noqa: E402  复用 load/month_end/run_origin/FIRMS

ORIG8 = R.ORIG8
OUT = BASE + "/work_r22"

# 需要被 PIT/LOCF 覆盖的实际派生列（其余列沿用 r21）
DERIVED = {
    "R": "实际经营流入R_t_万元",
    "O": "实际产值_万元",
    "NCF": "月度净现金流_万元",
    "D": "回款偏差D_t_万元",
}
COVER_COLS = ([f"{n}_lag{k}" for n in ("R", "O", "NCF") for k in (1, 2, 3)]
              + [f"{n}_rollmean3" for n in ("R", "O", "NCF")]
              + ["D_rollmean3"])


def build_panel(df, X_base, pub_eff):
    months = df["月度序号"].values
    pub = pd.to_datetime(pub_eff)
    uniq_m = np.sort(df["月度序号"].unique())
    me = {m: M.month_end(df, int(m)) for m in uniq_m}

    raw = {n: pd.to_numeric(df[c], errors="coerce").astype(float)
           for n, c in DERIVED.items()}
    col_idx = {c: i for i, c in enumerate(X_base.columns)}
    Xarr = X_base.values.copy()

    for m in uniq_m:
        asof = me[int(m)]
        avail = (pub <= asof).values
        rowmask = months == m
        feats = {}
        for n, ser in raw.items():
            v = ser.values.copy()
            v[~avail] = np.nan
            # LOCF：仅在已发布值上沿业务月向前填充（不使用未来/未发布）
            s = pd.Series(v, index=df.index)
            s = s.groupby(df["项目编号"]).ffill()
            gs = s.groupby(df["项目编号"])
            if n in ("R", "O", "NCF"):
                for k in (1, 2, 3):
                    feats[f"{n}_lag{k}"] = gs.shift(k).values
                feats[f"{n}_rollmean3"] = gs.shift(1).rolling(3).mean().values
            else:  # D
                feats["D_rollmean3"] = gs.shift(1).rolling(3).mean().values
        for c, vals in feats.items():
            Xarr[rowmask, col_idx[c]] = np.nan_to_num(
                vals[rowmask], nan=0.0, posinf=0.0, neginf=0.0)
    return pd.DataFrame(Xarr, columns=X_base.columns, index=X_base.index)


def summarize(df, X, groups, h, cuts, pub_eff, pit, n_boot=5000, infer=True):
    block_len = 1 if h == 1 else h
    asofs = {c: M.month_end(df, c) for c in cuts}
    series, ntr, drop = {}, [], []
    for g, fc in [("G1", False), ("G2", False), ("G3", False), ("G4", True)]:
        P, A = [], []
        for cut in cuts:
            p, a, dg = M.run_origin(
                df, X, groups, g, h, cut, asofs[cut], pub_eff, pit, future_c=fc)
            P.append(p); A.append(a)
            if g == "G1":
                ntr.append(dg["n_train"]); drop.append(dg["n_label_drop"])
        P = np.array(P); A = np.array(A)
        ae = np.abs(A - P)
        series[g] = {"pred": [round(float(x), 2) for x in P],
                      "actual": [round(float(x), 2) for x in A],
                      "wape": round(R.wape_from_ae(ae, A), 3),
                      "mae": round(float(ae.mean()), 2)}
    out = {"models": series, "n_train": ntr, "n_label_drop": drop}
    if infer:
        for pair, (ka, kb) in {"G3-G1": ("G1", "G3"), "G4-G3": ("G3", "G4")}.items():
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
                "tost_ci90": tost.get("ci90")}
    return out


def run_firm(code, n_boot=5000, doses=(0, 1, 2)):
    df, X_naive, groups = M.load_firm(code)
    pub0 = pd.to_datetime(df["_pub"])
    cuts = [o for o in ORIG8 if o + 3 <= int(df["月度序号"].max())]
    res = {"label": M.FIRMS[code]["label"], "n_rows": int(len(df)),
           "cuts": cuts,
           "rule": "walk-forward asof=决策月末; 实际列LOCF; 标签按评估原点发布过滤; C不掩码",
           "h": {}}
    for h in (1, 3):
        block = {"naive": summarize(df, X_naive, groups, h, cuts, pub0,
                                    pit=False, n_boot=n_boot, infer=True)}
        for k in doses:
            pubk = pub0 + pd.DateOffset(months=k) if k else pub0
            Xp = build_panel(df, X_naive, pubk)
            block[f"pit_locf_k{k}"] = summarize(
                df, Xp, groups, h, cuts, pubk, pit=True,
                n_boot=n_boot, infer=(k == 0))
        res["h"][f"h{h}"] = block
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--firms", default="ENT-001")
    ap.add_argument("--boot", type=int, default=5000)
    args = ap.parse_args()
    codes = list(M.FIRMS) if args.firms == "all" else args.firms.split(",")
    out = {"seed": R.SEED, "method": "strict PIT walk-forward LOCF",
           "note": "独立敏感性，不替换r19/r21主表；8重叠原点/4主体/嵌套面板，探索性；G4前视反事实。",
           "firms": {}}
    for code in codes:
        print(">>> WF-PIT", code, flush=True)
        try:
            out["firms"][code] = run_firm(code, args.boot)
            for hk in ("h1", "h3"):
                b = out["firms"][code]["h"][hk]
                print(f"  {hk} naive=",
                      [b["naive"]["models"][g]["wape"] for g in ("G1", "G2", "G3", "G4")],
                      " k0=",
                      [b["pit_locf_k0"]["models"][g]["wape"] for g in ("G1", "G2", "G3", "G4")],
                      " k1=",
                      [b["pit_locf_k1"]["models"][g]["wape"] for g in ("G1", "G2", "G3")],
                      " k2=",
                      [b["pit_locf_k2"]["models"][g]["wape"] for g in ("G1", "G2", "G3")],
                      flush=True)
        except Exception as e:
            import traceback
            out["firms"][code] = {"error": repr(e), "tb": traceback.format_exc()[-1500:]}
            print("ERROR", repr(e), flush=True)
    tag = "all" if args.firms == "all" else args.firms.replace(",", "_")
    path = f"{OUT}/pit_walkforward_{tag}.json"
    with open(path, "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)
    print("SAVED", path)


if __name__ == "__main__":
    main()
