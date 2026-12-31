# -*- coding: utf-8 -*-
"""r19 第二批：受控泄露“剂量-响应”与固定 h 字段缺失敏感性。

硬边界（写入论文/清单时不得升级表述）：
- 所有“未来信息”列都是人为注入的受控反事实，用于量化点时泄露的影响量级与
  单调性，不是模型可达精度，更不是真实审批/入账时滞。
- 字段缺失实验固定预测视野 h、目标月与发起原点，仅在预测行把指定“最新期通道”
  替换为训练集中位数，模拟“该字段发布延迟/缺失”的填充压力；它不延长视野、
  不包含真实申请-批复-入账时间戳，因此不能解释为真实审批周期。
- 严格的 vintage（同一目标月多版本合同/回款）与审批时滞识别需要发布/入账时间戳
  与合同变更签证字段，现有 22 列面板不具备，见“跑不出清单”。

输出 work_r19/dose_mask_results.json。种子固定，Ridge(alpha=1)，8 原点，
口径与 work_r10/p2_models.py 一致。
"""
import sys, json, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

BASE = "${CASHFLOW_ROOT}"
sys.path.insert(0, BASE + "/work_final/reproduce_p2/recovered_src")
import rebuild_a_data as AD  # noqa
from sklearn.linear_model import Ridge  # noqa
from sklearn.preprocessing import StandardScaler  # noqa

AD.REAL = BASE + "/work_review/firm_A_panel.xlsx"
OUT = BASE + "/work_r19/dose_mask_results.json"
ORIG8 = [60, 66, 72, 78, 84, 90, 96, 102]
SEED = 2026

df, X = AD.load_panel()
AD.group_cols(X)
MONTHS = df["月度序号"].values; PROJ = df["项目编号"].values
TGT = df["_target"].values; C = df["_C"].values
Xv = X.values; COL = {c: i for i, c in enumerate(X.columns)}


def align(v, m, p, h):
    lk = pd.DataFrame({"m": m, "p": p, "v": v}).set_index(["p", "m"])["v"]
    keys = list(zip(p, m + h))
    return np.nan_to_num(np.array([lk.get(k, np.nan) for k in keys]), nan=0.0)


def wape(a, p):
    return float(np.abs(a - p).sum() / np.abs(a).sum() * 100)


def run(h, o, inject=None, mask_substr=None, rng=None):
    """返回该原点企业层 (pred, actual)。inject:
    None | ('R_alpha',a) | ('R_noise',sd) | ('C_alpha',a) | ('C_mean',k)
    mask_substr: 预测行需用训练中位数填充的列名子串列表。
    """
    y_al = align(TGT, MONTHS, PROJ, h)
    cidx = [COL[c] for c in AD.GROUPS["G3"]]
    tr = MONTHS <= o - h
    pm = MONTHS == o
    Xtr = Xv[tr][:, cidx].copy()
    Xp = Xv[pm][:, cidx].copy()
    ytr = y_al[tr]

    extra_tr = extra_p = None
    if inject is not None:
        kind = inject[0]
        if kind in ("R_alpha", "R_noise"):
            fut = y_al  # 对齐后的目标期实际 R（训练行即训练目标）
            mu = float(ytr.mean())
            if kind == "R_alpha":
                a = inject[1]
                z = a * fut + (1 - a) * mu
            else:
                sd = inject[1] * float(ytr.std() + 1e-9)
                z = fut + rng.normal(0, sd, size=fut.shape)
            extra_tr, extra_p = z[tr], z[pm]
        elif kind == "C_alpha":
            a = inject[1]
            cf = align(C, MONTHS, PROJ, h)
            mu = float(cf[tr].mean())
            z = a * cf + (1 - a) * mu
            extra_tr, extra_p = z[tr], z[pm]
        elif kind == "C_mean":
            k = inject[1]
            cs = sum(align(C, MONTHS, PROJ, hh) for hh in range(h, h + k)) / k
            extra_tr, extra_p = cs[tr], cs[pm]
    if extra_tr is not None:
        Xtr = np.column_stack([Xtr, extra_tr])
        Xp = np.column_stack([Xp, extra_p])

    if mask_substr:
        names = AD.GROUPS["G3"]
        for sub in mask_substr:
            cols = [j for j, nm in enumerate(names) if sub in nm]
            for j in cols:
                med = np.nanmedian(Xtr[:, j])
                Xp[:, j] = med

    sc = StandardScaler().fit(Xtr)
    mdl = Ridge(alpha=1.0)
    mdl.fit(sc.transform(Xtr), ytr)
    pred = np.maximum(mdl.predict(sc.transform(Xp)), 0)
    tm = MONTHS == o + h
    amap = dict(zip(PROJ[tm], TGT[tm]))
    actual = np.array([amap.get(p, 0.0) for p in PROJ[pm]])
    return pred.sum(), actual.sum()


def aggregate(h, **kw):
    P, A = [], []
    rng = np.random.default_rng(SEED)
    for o in ORIG8:
        p, a = run(h, o, rng=rng, **kw)
        P.append(p); A.append(a)
    P = np.array(P); A = np.array(A)
    return {"wape": round(wape(A, P), 3),
            "mae": round(float(np.abs(A - P).mean()), 2),
            "pred_sum": round(float(P.sum()), 1),
            "actual_sum": round(float(A.sum()), 1)}


def main():
    res = {"meta": {"origins": ORIG8, "model": "Ridge(alpha=1)", "seed": SEED,
                    "note": "受控合成注入/字段缺失代理；非可达精度、非真实时滞"},
           "dose_response": {}, "field_mask": {}}

    print("== 剂量响应 ==")
    for h in (1, 3):
        blk = {"G3_clean": aggregate(h)}
        for a in (0.25, 0.5, 0.75, 1.0):
            blk[f"R_alpha_{a}"] = aggregate(h, inject=("R_alpha", a))
        for sd in (0.1, 0.25, 0.5, 1.0):
            blk[f"R_noise_{sd}"] = aggregate(h, inject=("R_noise", sd))
        for a in (0.25, 0.5, 0.75, 1.0):
            blk[f"C_alpha_{a}"] = aggregate(h, inject=("C_alpha", a))
        for k in (1, 3, 6):
            blk[f"C_mean_k{k}"] = aggregate(h, inject=("C_mean", k))
        res["dose_response"][f"h{h}"] = blk
        print(f"h{h}:", {k: v["wape"] for k, v in blk.items()})

    print("== 固定h字段缺失（预测行中位数填充）==")
    masks = {
        "mask_C_lag0": ["C_lag0"],
        "mask_C_lag1": ["C_lag1"],
        "mask_D_rollmean3": ["D_rollmean3"],
        "mask_R_lag1": ["R_lag1"],
        "mask_all_contract_prior": ["C_lag0", "C_lag1", "D_rollmean3",
                                     "C0_norm", "prepay", "prog", "warr",
                                     "lagpay"],
    }
    for h in (1, 3):
        blk = {"G3_full": aggregate(h)}
        for nm, subs in masks.items():
            blk[nm] = aggregate(h, mask_substr=subs)
        res["field_mask"][f"h{h}"] = blk
        print(f"h{h}:", {k: v["wape"] for k, v in blk.items()})

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("SAVED", OUT)


if __name__ == "__main__":
    main()
