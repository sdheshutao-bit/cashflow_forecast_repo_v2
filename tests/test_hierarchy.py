# -*- coding: utf-8 -*-
"""层级矩阵与一致性调和单元测试。"""

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import synthetic_data as sd
import hierarchy as hc


def test_aggregation_matrix_shape():
    S = hc.build_aggregation_matrix()
    assert S.shape == (64, 60)
    # 企业层全 1，叶子层为单位阵
    assert S[0].sum() == 60
    assert np.allclose(S[4:], np.eye(60))
    # 三个项目群各 20 个项目且互不重叠
    group_rows = S[1:4]
    assert np.allclose(group_rows.sum(axis=1), 20)
    assert np.allclose(group_rows.sum(axis=0), 1)


def test_reconciled_forecast_is_coherent():
    panel = sd.make_synthetic_panel()
    S = hc.build_aggregation_matrix()
    rng = np.random.default_rng(0)
    base = rng.normal(size=(12, 64))
    cal_resid = rng.normal(size=(12, 64))
    for method in ("BU", "OLS", "WLS", "MinT"):
        tilde = hc.reconcile(base, S, cal_resid, method)
        # 相干误差清零（机器精度内）
        assert hc.coherence_error(tilde.mean(axis=0), S) < 1e-6
        # 调和结果落在 S 列空间：tilde == S @ bottom
        assert np.allclose(tilde, (S @ tilde[:, -60:].T).T)


def test_coherence_error_positive_for_independent_forecast():
    S = hc.build_aggregation_matrix()
    base = np.ones(64)
    base[0] = 100.0          # 企业层独立预测不等于叶子之和
    assert hc.coherence_error(base, S) > 0


def test_zero_truncated_interval_bounds():
    rng = np.random.default_rng(1)
    actual_cal = rng.normal(size=(12, 64))
    tilde_cal = rng.normal(size=(12, 64))
    tilde_test = rng.normal(size=(18, 64))
    out = hc.zero_truncated_interval(actual_cal, tilde_cal, tilde_test)
    assert out["分位数q"] >= 0
    assert np.all(out["零截断下界"] >= 0)
    assert out["零截断平均宽度"] <= out["对称平均宽度"] + 1e-9
