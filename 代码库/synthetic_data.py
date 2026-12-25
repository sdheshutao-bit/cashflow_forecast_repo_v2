# -*- coding: utf-8 -*-
"""合成数据生成。

真实企业面板涉及脱敏商业数据，不随公开仓库发布。本模块用可复现的随机过程
生成结构一致的合成序列与合成面板（60 项目 × 108 个月），使读者无需真实
数据即可一键复现全部实验流程。固定随机种子保证结果可重复。
"""

import math
import numpy as np
import pandas as pd

N_MONTHS = 108
N_PROJECTS = 60
GROUPS = ["华东区域项目群", "华南区域项目群", "海外EPC项目群"]


def make_demo_series(n=N_MONTHS, period=12, seed=42):
    """生成 108 个月的合成企业层现金流：趋势 + 季节 + 异方差噪声 + 尾部抬升。"""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    trend = 3000 + 26 * t                                  # 缓慢上升趋势
    seasonal = 900 * np.sin(2 * math.pi * t / period)      # 年度季节
    vol = 400 + 6 * t                                      # 波动率随时间增大
    noise = rng.normal(0, 1, n) * vol
    y = trend + seasonal + noise
    y[90:] += 1200                                         # 模拟尾部回款集中漂移
    return y


def make_synthetic_panel(seed=42):
    """生成 60 项目 × 108 月（6,480 行）的合成面板。

    返回 DataFrame，字段与真实面板核心字段对应：
    项目编号、所属项目群、月度序号、合同金额、计划基线回款 C、
    实际经营流入 R、回款偏差 D。
    """
    rng = np.random.default_rng(seed)
    project_ids = [f"PRJ-{i:03d}" for i in range(1, N_PROJECTS + 1)]
    t = np.arange(1, N_MONTHS + 1)

    # 每个项目的固定规模与相位，体现项目间异质性
    base_scale = rng.uniform(120, 480, N_PROJECTS)
    phase = rng.uniform(0, 2 * math.pi, N_PROJECTS)
    contract_amount = rng.uniform(30000, 90000, N_PROJECTS)

    records = []
    for i, pid in enumerate(project_ids):
        group = GROUPS[i // 20]
        # 计划基线：随工期推进的趋势 + 年度季节
        c = (base_scale[i]
             + 2.2 * t
             + 0.35 * base_scale[i] * np.sin(2 * math.pi * t / 12 + phase[i]))
        # 实际流入：基线 + 异方差噪声，尾部 18 个月叠加集中回款漂移
        vol = 0.18 * c + 20
        r = c + rng.normal(0, vol)
        r[90:] += 0.12 * c[90:]
        r = np.maximum(r, 0)                                # 流入非负
        d = r - c
        for j in range(N_MONTHS):
            records.append({
                "项目编号": pid,
                "所属项目群": group,
                "月度序号": int(t[j]),
                "合同金额": round(float(contract_amount[i]), 2),
                "计划基线回款C": round(float(c[j]), 2),
                "实际经营流入R": round(float(r[j]), 2),
                "回款偏差D": round(float(d[j]), 2),
            })
    return pd.DataFrame(records)


def enterprise_series(panel):
    """把项目面板按月份汇总为企业层一维序列（与真实数据勾稽规则一致）。"""
    agg = panel.groupby("月度序号")["实际经营流入R"].sum().sort_index()
    return agg.to_numpy(dtype=float)


if __name__ == "__main__":
    panel = make_synthetic_panel()
    print("合成面板形状:", panel.shape)
    print(panel.head(3).to_string(index=False))
    y = enterprise_series(panel)
    print("企业层序列长度:", len(y), "| 月均:", round(float(y.mean()), 2))
#（注：内容由AI生成）
