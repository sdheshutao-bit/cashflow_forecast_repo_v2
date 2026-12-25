# -*- coding: utf-8 -*-
"""分裂/分块保形预测区间与滚动原点评估。"""

import math
import numpy as np
import pandas as pd

from baselines import seasonal_naive_forecast


def interval_coverage(y_true, lower, upper):
    """实际覆盖率（%）：真实值落在区间内的比例。"""
    y_true = np.asarray(y_true)
    return float(np.mean((y_true >= lower) & (y_true <= upper)) * 100.0)


def average_width(lower, upper):
    """平均区间宽度。"""
    return float(np.mean(np.asarray(upper) - np.asarray(lower)))


def conformal_quantile(scores, alpha):
    """有限样本修正的保形分位数：k=ceil((n+1)(1−alpha))，取第 k 个次序统计量。"""
    n = len(scores)
    order = np.sort(np.asarray(scores))
    k = min(max(math.ceil((n + 1) * (1 - alpha)), 1), n)
    return float(order[k - 1])


def split_conformal(point_pred, cal_actual, cal_pred, alpha=0.10):
    """分裂保形：以校准集绝对残差为非一致性得分。返回 (下界, 上界, 分位数)。"""
    q = conformal_quantile(np.abs(np.asarray(cal_actual) - np.asarray(cal_pred)), alpha)
    return np.asarray(point_pred) - q, np.asarray(point_pred) + q, q


def block_conformal(point_pred, cal_actual, cal_pred, alpha=0.10, block_length=3):
    """分块保形（处理时序相关的保守方案）。

    校准期切成不重叠连续块，每块取块内最大绝对残差为块得分，再对块得分取
    分位数，块内依赖被整体保留。返回 (下界, 上界, 块分位数, 块数)。
    """
    resid = np.abs(np.asarray(cal_actual) - np.asarray(cal_pred))
    n_blocks = len(resid) // block_length
    block_scores = [resid[i * block_length:(i + 1) * block_length].max()
                    for i in range(n_blocks)]
    q = conformal_quantile(block_scores, alpha)
    return np.asarray(point_pred) - q, np.asarray(point_pred) + q, q, n_blocks


def rolling_origin_conformal(series, origins, cal_len=12, horizon=3,
                             alpha=0.10, block_length=3, period=12):
    """滚动原点评估：每个原点只用其之前数据，预测之后 horizon 步。

    点预测器这里用季节朴素；实际使用时可整体替换为 MLP/Ridge 预测数组。
    """
    series = np.asarray(series)
    rows = []
    for origin in origins:
        tr = series[:origin - cal_len]
        cal = series[origin - cal_len:origin]
        test = series[origin:origin + horizon]

        cal_pred = seasonal_naive_forecast(tr, cal_len, period)
        test_pred = seasonal_naive_forecast(series[:origin], horizon, period)

        lo_s, hi_s, _ = split_conformal(test_pred, cal, cal_pred, alpha)
        lo_b, hi_b, _, nb = block_conformal(test_pred, cal, cal_pred, alpha, block_length)

        rows.append({
            "原点": origin,
            "分裂覆盖率%": interval_coverage(test, lo_s, hi_s),
            "分裂宽度": round(average_width(lo_s, hi_s), 2),
            "分块覆盖率%": interval_coverage(test, lo_b, hi_b),
            "分块宽度": round(average_width(lo_b, hi_b), 2),
            "块数": nb,
        })
    return pd.DataFrame(rows)
#（注：内容由AI生成）
