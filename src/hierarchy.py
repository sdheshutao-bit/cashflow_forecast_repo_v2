# -*- coding: utf-8 -*-
"""三级层级加总矩阵与线性投影一致性调和。

对应论文《分层现金流预测的一致性调和方法研究》：
1. 经营流入口径的 0-1 加总矩阵 S_R（64×60：1 企业层 + 3 项目群 + 60 项目）；
2. BU / OLS / WLS / MinT-Shrink 四种调和，统一为投影 ỹ = S_R P ŷ_base；
3. 小样本（n_cal=12 < m=64）下对权重阵加岭正则 εI 并以伪逆求解；
4. 调和后企业层保形区间与零截断。
"""

import numpy as np

from baselines import wape
from conformal import conformal_quantile

# 岭正则与收缩参数（与论文一致）
EPS = 1e-6
SHRINK_LAMBDA = 0.3


def build_aggregation_matrix(group_sizes=(20, 20, 20)):
    """构建经营流入口径加总矩阵 S_R。

    行顺序：第 0 行企业层（全 1），第 1..g 行各项目群指示块，
    其后为单位阵（项目叶子）。列顺序为项目叶子。
    """
    n_projects = int(sum(group_sizes))
    n_groups = len(group_sizes)
    n_rows = 1 + n_groups + n_projects
    S = np.zeros((n_rows, n_projects), dtype=float)
    S[0, :] = 1.0                                  # 企业层 = 全部项目之和
    col = 0
    for g, size in enumerate(group_sizes):
        S[1 + g, col:col + size] = 1.0            # 项目群 = 群内项目之和
        col += size
    S[1 + n_groups:, :] = np.eye(n_projects)       # 叶子层恒等映射
    return S


def coherence_error(base_forecast, S):
    """基础（未调和）预测的最大跨层级失配。

    以自底向上向量 S b 为相干基准，比较各上层节点的独立预测值，
    返回最大绝对差额；调和后该值应为 0。
    """
    base_forecast = np.asarray(base_forecast, dtype=float)
    n_bottom = S.shape[1]
    bottom = base_forecast[-n_bottom:]
    bottom_up = S @ bottom
    n_upper = base_forecast.shape[0] - n_bottom
    return float(np.max(np.abs(base_forecast[:n_upper] - bottom_up[:n_upper])))


def _weight_matrix(cal_residuals, method, lam=SHRINK_LAMBDA, eps=EPS):
    """按调和方法构造节点权重阵 W（m×m）。"""
    cal_residuals = np.asarray(cal_residuals, dtype=float)
    m = cal_residuals.shape[1]
    if method == "OLS":
        W = np.eye(m)
    elif method == "WLS":
        W = np.diag(np.var(cal_residuals, axis=0, ddof=1))
    elif method == "MinT":
        sample_cov = np.cov(cal_residuals, rowvar=False, ddof=1)
        if sample_cov.ndim == 0:                   # 单节点退化情形
            sample_cov = np.array([[float(sample_cov)]])
        diag_cov = np.diag(np.diag(sample_cov))
        W = (1.0 - lam) * sample_cov + lam * diag_cov
    else:
        raise ValueError(f"未知调和方法: {method}")
    return W + eps * np.eye(m)


def projection_matrix(S, cal_residuals, method, lam=SHRINK_LAMBDA, eps=EPS):
    """求解投影矩阵 P = (S' W S)^+ S' W。"""
    W = _weight_matrix(cal_residuals, method, lam, eps)
    StW = S.T @ W
    return np.linalg.pinv(StW @ S) @ StW


def reconcile(base_forecast, S, cal_residuals, method,
              lam=SHRINK_LAMBDA, eps=EPS):
    """对单个时点或一组时点的基础预测执行调和。

    base_forecast : 形状 (m,) 或 (n, m)；返回同形状的相干预测。
    """
    base_forecast = np.asarray(base_forecast, dtype=float)
    n_bottom = S.shape[1]
    if method == "BU":                            # 自底向上：直接累加叶子
        if base_forecast.ndim == 1:
            return S @ base_forecast[-n_bottom:]
        return (S @ base_forecast[:, -n_bottom:].T).T
    P = projection_matrix(S, cal_residuals, method, lam, eps)
    if base_forecast.ndim == 1:
        return S @ P @ base_forecast
    return (S @ P @ base_forecast.T).T


def level_weighted_wape(actual, forecast, n_upper, n_groups):
    """按各层实际流入总量加权的整体 WAPE（表 5 口径）。

    分层计算层内绝对误差之和 / 层内实际总量，再以各层实际总量占比加权。
    """
    actual = np.asarray(actual, dtype=float)
    forecast = np.asarray(forecast, dtype=float)
    if actual.ndim == 1:
        actual, forecast = actual[None, :], forecast[None, :]
    # 行段：企业层 1 行、项目群 n_groups 行、项目叶子其余
    slices = [slice(0, 1), slice(1, 1 + n_groups), slice(1 + n_groups, None)]
    numers, denoms = [], []
    for sl in slices:
        numers.append(np.abs(actual[:, sl] - forecast[:, sl]).sum())
        denoms.append(np.abs(actual[:, sl]).sum())
    numers, denoms = np.array(numers), np.array(denoms)
    total = denoms.sum()
    return float(np.sum(numers / denoms * denoms / total) * 100.0)


def enterprise_wape_series(actual_panel, forecast_panel):
    """企业层（第 0 节点）逐月 WAPE。"""
    actual_panel = np.asarray(actual_panel, dtype=float)
    forecast_panel = np.asarray(forecast_panel, dtype=float)
    return wape(actual_panel[:, 0], forecast_panel[:, 0])


def zero_truncated_interval(actual_cal, tilde_cal, tilde_test, alpha=0.10):
    """调和后企业层保形区间（含零截断）。

    以校准期企业层绝对残差为非一致性得分，返回对称区间与零截断区间的
    覆盖率、平均宽度及分位数。
    """
    actual_cal = np.asarray(actual_cal, dtype=float)
    tilde_cal = np.asarray(tilde_cal, dtype=float)
    tilde_test = np.asarray(tilde_test, dtype=float)
    scores = np.abs(actual_cal[:, 0] - tilde_cal[:, 0])
    q = conformal_quantile(scores, alpha)

    sym_lo, sym_hi = tilde_test[:, 0] - q, tilde_test[:, 0] + q
    zero_lo = np.maximum(0.0, sym_lo)
    return {
        "分位数q": q,
        "对称下界均值": float(sym_lo.mean()),
        "对称平均宽度": float((sym_hi - sym_lo).mean()),
        "零截断平均宽度": float((sym_hi - zero_lo).mean()),
        "零截断下界": zero_lo,
        "零截断上界": sym_hi,
    }
