# -*- coding: utf-8 -*-
"""点预测基准、评价指标与 Diebold-Mariano 显著性检验。"""

import math
import numpy as np
from scipy import stats


# ---------------- 点预测基准 ----------------
def naive_forecast(history, h):
    """朴素预测：未来 h 步都等于最近一个观测。"""
    return np.repeat(history[-1], h)


def seasonal_naive_forecast(history, h, period=12):
    """季节朴素：未来第 k 步等于上一周期同一位置（月度 period=12）。"""
    out = []
    for k in range(1, h + 1):
        idx = len(history) - period + ((k - 1) % period)
        out.append(history[idx])
    return np.array(out)


def mean_forecast(history, h):
    """均值法基准：未来 h 步等于历史均值。"""
    return np.repeat(np.asarray(history).mean(), h)


# ---------------- 评价指标 ----------------
def mae(y_true, y_pred):
    """平均绝对误差。"""
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def wape(y_true, y_pred):
    """加权绝对百分比误差（%），分母为实际值绝对值之和，避免除零。"""
    y_true = np.asarray(y_true)
    return float(np.sum(np.abs(y_true - np.asarray(y_pred)))
                 / np.sum(np.abs(y_true)) * 100.0)


def in_sample_naive_mae(train, seasonal_period=1):
    """训练期 in-sample 基准 MAE，作为 MASE 缩放分母。"""
    train = np.asarray(train)
    errors = train[seasonal_period:] - train[:-seasonal_period]
    return float(np.mean(np.abs(errors)))


def mase(y_true, y_pred, train, seasonal_period=1):
    """MASE = 测试 MAE / 训练期 in-sample 基准 MAE。

    小于 1 优于对应朴素基准，大于 1 尚未跑赢。
    """
    return mae(y_true, y_pred) / in_sample_naive_mae(train, seasonal_period)


# ---------------- Diebold-Mariano 检验 ----------------
def diebold_mariano(err1, err2, horizon=1, loss="squared"):
    """比较两种预测方法的精度。

    err1, err2 : 同一测试区间两方法的误差数组
    horizon    : 预测步长，决定 HAC 截断滞后 (h−1)
    loss       : "squared" 平方误差或 "absolute" 绝对误差
    返回 (DM 统计量, p 值, 结论)；原假设 H0：两方法精度相同。
    """
    err1, err2 = np.asarray(err1), np.asarray(err2)
    n = len(err1)
    if loss == "absolute":
        d = np.abs(err1) - np.abs(err2)
    else:
        d = err1 ** 2 - err2 ** 2
    d_bar = d.mean()

    # HAC 长期方差：gamma0 + 2*sum(gamma_k)，Bartlett 权重，截断到 horizon−1
    gamma0 = np.mean((d - d_bar) ** 2)
    lrv = gamma0
    for k in range(1, horizon):
        gamma_k = np.mean((d[k:] - d_bar) * (d[:-k] - d_bar))
        lrv += 2.0 * (1.0 - k / horizon) * gamma_k
    lrv = max(lrv, 1e-12)

    dm_raw = d_bar / math.sqrt(lrv / n)
    correction = (n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n
    dm_stat = dm_raw * math.sqrt(max(correction, 1e-12))
    p_value = 2.0 * (1.0 - stats.t.cdf(abs(dm_stat), df=n - 1))
    verdict = "拒绝H0，精度差异显著" if p_value < 0.05 else "不能拒绝H0，差异不显著"
    return float(dm_stat), float(p_value), verdict
#（注：内容由AI生成）
