# -*- coding: utf-8 -*-
"""r15 审计修正：P2 企业层朴素/季节朴素基准的统一口径重算。

统一口径（替代早期“多步路径拼接 + 月份索引错位”结果）：
- 8 个滚动原点 ORIGINS = [60, 66, 72, 78, 84, 90, 96, 102]；
- 对每个步长 h，仅取第 h 个目标月 t = o + h 的“单点直接预测”，
  h=1/3/6 各 8 个企业层目标点（不再把未来 h 个月路径拼接成 24/48 点）；
- Naive：用原点月实际流入 R_o 预测 R_{o+h}（随机游走）；
- 季节朴素：用标准 12 个月同比 R_{o+h-12}；
- 企业层序列由 60 个项目按“月度序号”汇总；
- WAPE = sum|A-P| / sum|A| * 100，MAE 为 8 个目标点的均值；
- DM 检验（naive 相对 seasonal）沿用 p2_models.dm：Bartlett/HAC 截断 h-1
  与 Harvey 小样本修正，自由度 n-1=7；n=8 下仅作描述性参考。

真实脱敏 Excel 不随代码仓库分发，运行前通过 --xlsx 或环境变量
CASHFLOW_XLSX 指定本地文件；默认明细表名为
“4_项目级月度明细面板(6480行)”，关键列：项目编号、月度序号、
实际经营流入R_t_万元。

用法：
    python recompute_p2_naive_direct.py \
        --xlsx /path/to/uploaded_1230.xlsx \
        --out p2_naive_direct.json
"""
import argparse
import json
import math
import os

import numpy as np
import pandas as pd
from scipy import stats

ORIGINS = [60, 66, 72, 78, 84, 90, 96, 102]
HORIZONS = [1, 3, 6]
VALUE_COL = "实际经营流入R_t_万元"
MONTH_COL = "月度序号"
PROJ_COL = "项目编号"


def dm(e1, e2, h):
    """与 experiments/r10_rebuild/p2_models.py 中 dm 完全一致。"""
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
    return [round(float(st), 3), round(float(p), 4)]


def evaluate(series, h, seasonal=False):
    actual, pred = [], []
    for o in ORIGINS:
        t = o + h
        lag = 12 if seasonal else h  # seasonal: R_{t-12}; naive: R_{t-h}=R_o
        b = t - lag
        if t in series.index and b in series.index and t <= 108 and b >= 1:
            actual.append(float(series.loc[t]))
            pred.append(float(series.loc[b]))
    a = np.asarray(actual)
    p = np.asarray(pred)
    wape = float(np.abs(a - p).sum() / np.abs(a).sum() * 100)
    mae = float(np.abs(a - p).mean())
    return {"n": int(len(a)), "wape": round(wape, 2), "mae": round(mae, 2)}, a, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsx", default=os.environ.get("CASHFLOW_XLSX"))
    ap.add_argument("--sheet", default="4_项目级月度明细面板(6480行)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if not args.xlsx:
        raise SystemExit("请通过 --xlsx 或环境变量 CASHFLOW_XLSX 指定脱敏明细 Excel。")

    df = pd.read_excel(args.xlsx, sheet_name=args.sheet)
    missing = {PROJ_COL, MONTH_COL, VALUE_COL} - set(df.columns)
    if missing:
        raise SystemExit(f"明细表缺少必要列：{missing}；实际列：{list(df.columns)}")

    ent = (df.pivot_table(index=MONTH_COL, values=VALUE_COL, aggfunc="sum")
             .sort_index()[VALUE_COL])

    result = {
        "meta": {
            "origins": ORIGINS,
            "definition": ("h步直接单点: 原点o用R_o预测R_{o+h}; "
                           "季节用R_{o+h-12}; 企业层60项目汇总; "
                           "WAPE=sum|A-P|/sum|A|"),
            "note": "替代旧路径拼接h3/h6与月份索引错位(滞后11)的季节值。",
        },
        "naive": {},
        "seasonal": {},
    }
    errors = {}
    for h in HORIZONS:
        nv, a, pn = evaluate(ent, h, seasonal=False)
        sv, _, ps = evaluate(ent, h, seasonal=True)
        result["naive"][f"h{h}"] = nv
        result["seasonal"][f"h{h}"] = sv
        errors[h] = (a - pn, a - ps)

    for h in (1, 3):
        e_naive, e_seas = errors[h]
        stat, pval = dm(e_naive, e_seas, h)
        result[f"DM_naive_vs_seasonal_h{h}"] = [stat, pval]

    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
