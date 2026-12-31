# -*- coding: utf-8 -*-
"""r21 论文一跨经营主体复现：分层 WAPE / 调和失配 / λ(MinT收缩)扫描 /
固定 WLS 权重的滚动保形三元组（覆盖—宽度—非负截断宽度）。

设计：
- 四家 ENT-001..004，各自 60 项目；统一取前 108 个业务/到账月，主折 6:78/78:90/90:108，
  滚动原点与窗长完全沿用 work_r19/r19_lambda_conformal.py，保证 A 与 r19/r20 同口径、可逐值校验。
- 不修改 work_r10/work_r19 任何源文件；import 后按企业替换 E/PR/LC 三个模块的层级全局。
- R_t 为现金到账月（用户 2026-12-31 确认）；本实验是到账月口径滚动，不是严格发布日 PIT。
- 独立主体仅 4 个；项目—月嵌套、原点重叠，跨主体数字为探索性描述，不做大样本总体推断。
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
import sys, json, warnings, traceback
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

BASE = "${CASHFLOW_ROOT}"
ATT = "${HOME}/.doubao/agent_mode/workspace/.sessions/${CASHFLOW_SESSION}/attachments"
sys.path.insert(0, BASE + "/work_r10")
sys.path.insert(0, BASE + "/work_r19")

import p1_experiments as E          # noqa: E402
import p1_rolling as PR            # noqa: E402
import r19_lambda_conformal as LC  # noqa: E402

OUT = BASE + "/work_r21/cross_firm_p1.json"
N_MONTHS = 108

FIRMS = [
    {"code": "ENT-001", "name": "A",
     "path": BASE + "/work_review/firm_A_panel.xlsx",
     "sheet": "4_项目级月度明细面板(6480行)", "filter": False},
    {"code": "ENT-002", "name": "B",
     "path": ATT + "/firms_BCD_panel.xlsx",
     "sheet": "4_项目级月度明细面板(21600行)", "filter": True},
    {"code": "ENT-003", "name": "C",
     "path": ATT + "/firms_BCD_panel.xlsx",
     "sheet": "4_项目级月度明细面板(21600行)", "filter": True},
    {"code": "ENT-004", "name": "D",
     "path": ATT + "/firms_BCD_panel.xlsx",
     "sheet": "4_项目级月度明细面板(21600行)", "filter": True},
]


def load_firm(f):
    df = pd.read_excel(f["path"], sheet_name=f["sheet"])
    if f["filter"]:
        if "企业编码" not in df.columns:
            raise RuntimeError("对标文件缺少 企业编码 列")
        df = df[df["企业编码"] == f["code"]].copy()
    pids = sorted(df["项目编号"].unique())
    months = sorted(df["月度序号"].unique())
    if len(pids) != 60:
        raise RuntimeError(f"{f['code']} 项目数={len(pids)} !=60")
    if months[:N_MONTHS] != list(range(1, N_MONTHS + 1)):
        raise RuntimeError(f"{f['code']} 月度序号前108不连续: {months[:3]}...{months[-3:]}")
    df = df[df["月度序号"] <= N_MONTHS]
    R = df.pivot_table(index="项目编号", columns="月度序号",
                      values="实际经营流入R_t_万元", aggfunc="sum") \
           .reindex(index=pids, columns=range(1, N_MONTHS + 1)).to_numpy(float)
    C = df.pivot_table(index="项目编号", columns="月度序号",
                      values="计划基线回款C_t_万元", aggfunc="sum") \
           .reindex(index=pids, columns=range(1, N_MONTHS + 1)).to_numpy(float)
    gmap = df.drop_duplicates("项目编号").set_index("项目编号").loc[pids, "所属项目群"].to_numpy()
    groups = sorted(set(gmap))
    Y = np.vstack([R.sum(0, keepdims=True),
                   np.array([R[gmap == g].sum(0) for g in groups]), R])
    if Y.shape != (64, N_MONTHS):
        raise RuntimeError(f"Y shape {Y.shape}")
    return R, C, Y, groups, gmap, pids


def install_globals(R, C, Y, groups, gmap, pids):
    X = E.feature_matrix(R, C)
    S = E.build_S(gmap)
    # E 被 fit/pred/调和/指标函数引用
    E.R, E.C, E.Y, E.X, E.S = R, C, Y, X, S
    E.groups, E.gmap, E.pids = groups, gmap, pids
    # PR.fit_learning/feat_h 引用 PR 自己的全局
    PR.R, PR.C, PR.Y, PR.S = R, C, Y, S
    # LC.lambda_and_levels / rolling_conformal 引用 LC 全局
    LC.R, LC.C, LC.Y, LC.S = R, C, Y, S
    return X, S


def run_one(f):
    R, C, Y, groups, gmap, pids = load_firm(f)
    X, S = install_globals(R, C, Y, groups, gmap, pids)
    res = {"code": f["code"], "name": f["name"], "n_months": N_MONTHS,
           "groups": groups, "Y_enterprise_sum_wan": round(float(Y[0].sum()), 1)}
    for mdl in ("Ridge", "MLP"):
        print(f"  [{f['name']}] lambda/levels {mdl} ...", flush=True)
        res[f"lambda_{mdl}"] = LC.lambda_and_levels(mdl)
    for h in (1, 3):
        print(f"  [{f['name']}] rolling conformal h={h} ...", flush=True)
        res[f"conf_h{h}"] = LC.rolling_conformal(h, "Ridge")
    return res


def check_against_r19(a_res):
    """A 必须与 work_r19 锁定 JSON 一致（同代码/数据/种子）。"""
    rep = {"compared": [], "max_abs_diff": 0.0, "ok": True}
    try:
        lam19 = json.load(open(BASE + "/work_r19/lambda_levels.json", encoding="utf-8"))
        conf19 = json.load(open(BASE + "/work_r19/conformal_rolling.json", encoding="utf-8"))
        pairs = []
        for mdl in ("Ridge", "MLP"):
            for meth in ("Base", "BU", "WLS", "MinT_lam0.3"):
                for lv in ("ent", "grp", "proj"):
                    new = a_res[f"lambda_{mdl}"]["methods"].get(meth, {}).get(lv)
                    old = lam19[mdl]["methods"].get(
                        "MinT_lam0.3" if meth == "MinT_lam0.3" else meth, {}).get(lv)
                    if new is not None and old is not None:
                        pairs.append((f"lam.{mdl}.{meth}.{lv}", new, old))
        for h in ("h1", "h3"):
            for w in ("12", "18", "24"):
                for strat in ("symmetric", "asymmetric_bonferroni", "ewm_gamma095"):
                    for cov in ("80", "90", "95"):
                        for key in ("coverage_pct", "mean_width_nonneg"):
                            try:
                                new = a_res[f"conf_{h}"]["by_window"][w][strat][cov][key]
                                old = conf19[h]["by_window"][w][strat][cov][key]
                                pairs.append((f"conf.{h}.w{w}.{strat}.{cov}.{key}", new, old))
                            except Exception:
                                pass
        for name, new, old in pairs:
            d = abs(float(new) - float(old))
            rep["max_abs_diff"] = max(rep["max_abs_diff"], d)
            if d > 0.1:  # 覆盖百分点/宽度万元的宽松容差
                rep["ok"] = False
                rep["compared"].append({"item": name, "new": new, "old": old, "diff": d})
        rep["n_compared"] = len(pairs)
    except Exception as e:
        rep["ok"] = False
        rep["error"] = repr(e)
        rep["tb"] = traceback.format_exc()[-600:]
    return rep


def main():
    allres = {"note": "四主体前108月同协议；R_t=现金到账月；到账月口径非严格发布日PIT；4独立主体/嵌套/重叠原点。",
              "firms": {}}
    # A 先跑并校验
    fA = FIRMS[0]
    print(">>> A", flush=True)
    a_res = run_one(fA)
    allres["firms"]["ENT-001"] = a_res
    allres["a_check_r19"] = check_against_r19(a_res)
    print("A check:", json.dumps({k: v for k, v in allres["a_check_r19"].items()
                                  if k != "compared"}, ensure_ascii=False), flush=True)
    json.dump(allres, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    for f in FIRMS[1:]:
        print(">>>", f["code"], flush=True)
        try:
            allres["firms"][f["code"]] = run_one(f)
        except Exception as e:
            allres["firms"][f["code"]] = {"error": repr(e),
                                          "tb": traceback.format_exc()[-1200:]}
            print("ERROR", f["code"], repr(e), flush=True)
        json.dump(allres, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("SAVED", OUT, flush=True)


if __name__ == "__main__":
    main()
