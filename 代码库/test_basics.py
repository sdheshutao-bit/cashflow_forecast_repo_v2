# -*- coding: utf-8 -*-
"""单元测试：在仓库根目录执行 `python -m pytest` 或 `pytest`。"""

import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import synthetic_data as sd
import data_validation as dv
import baselines as bl
import conformal as cf
import contract_prior as cp


@pytest.fixture(scope="module")
def data():
    panel = sd.make_synthetic_panel()
    y = sd.enterprise_series(panel)
    return panel, y


# ---------- 评价指标 ----------
def test_mae_known_value():
    # 预测比实际每个点高 2，MAE 应为 2
    assert bl.mae(np.array([1, 2, 3]), np.array([3, 4, 5])) == pytest.approx(2.0)


def test_wape_range(data):
    panel, y = data
    pred = bl.naive_forecast(y[:90], 18)
    w = bl.wape(y[90:], pred)
    assert 0 <= w


def test_mase_sign():
    # MASE 为正且等于 MAE 与缩放分母之比
    train = np.array([1.0, 3, 2, 5])
    y_true = np.array([4.0, 6])
    y_pred = np.array([5.0, 5])
    assert bl.mase(y_true, y_pred, train, 1) == pytest.approx(
        bl.mae(y_true, y_pred) / bl.in_sample_naive_mae(train, 1))


# ---------- 保形 ----------
def test_conformal_bounds_and_width(data):
    panel, y = data
    train, cal, test = y[6:78], y[78:90], y[90:108]
    cal_pred = bl.seasonal_naive_forecast(train, 12, 12)
    test_pred = bl.seasonal_naive_forecast(y[:90], 18, 12)
    lo, hi, q = cf.split_conformal(test_pred, cal, cal_pred, 0.1)
    cov = cf.interval_coverage(test, lo, hi)
    assert 0.0 <= cov <= 100.0
    assert cf.average_width(lo, hi) >= 0
    assert q >= 0


def test_block_conformal_returns_blocks(data):
    panel, y = data
    train, cal = y[6:78], y[78:90]
    cal_pred = bl.seasonal_naive_forecast(train, 12, 12)
    _, _, q, n_blocks = cf.block_conformal(
        bl.seasonal_naive_forecast(y[:90], 18, 12), cal, cal_pred, 0.1, 3)
    assert n_blocks == 4
    assert q >= 0


# ---------- 勾稽与数据校验 ----------
def test_reconciliation_zero(data):
    panel, y = data
    assert dv.check_reconciliation(panel, y) == pytest.approx(0.0, abs=1e-6)


def test_validation_report_pass(data):
    panel, y = data
    report = dv.run_validation(panel, y)
    assert report["整体通过"] is True


# ---------- 双层分解恒等式 ----------
def test_two_layer_identity_closes(data):
    panel, y = data
    r, c = cp.aggregate_enterprise(panel)
    c0 = cp.initial_baseline(c)
    cv = cp.versioned_baseline(c, revision_months=(36, 60, 84))
    out = cp.two_layer_decomposition(r, c0, cv)
    assert out["恒等式闭合最大残差"] == pytest.approx(0.0, abs=1e-8)


# ---------- 防泄露协议 ----------
def test_information_set():
    assert cp.information_set(10, event_time=8, available_time=9) is True
    assert cp.information_set(8, event_time=8, available_time=9) is False


def test_no_leakage_assertion():
    assert cp.assert_no_leakage(10, np.array([8, 9, 10])) is True
    with pytest.raises(AssertionError):
        cp.assert_no_leakage(10, np.array([9, 11]))


# ---------- 哈希确定性 ----------
def test_hash_deterministic(data):
    panel, _ = data
    h1 = dv.sha256_dataframe(panel)
    h2 = dv.sha256_dataframe(panel.copy())
    assert h1 == h2
    changed = panel.copy()
    changed.loc[0, "实际经营流入R"] += 1.0
    assert dv.sha256_dataframe(changed) != h1


# ---------- Ridge 消融可运行 ----------
def test_ridge_ablation_shape(data):
    panel, y = data
    r, c = cp.aggregate_enterprise(panel)
    c0 = cp.initial_baseline(c)
    cv = cp.versioned_baseline(c)
    out = cp.ridge_ablation(r, c0, cv, [60, 66, 72, 78, 84, 90, 96, 102], 10.0, horizon=1)
    assert len(out) == 4
    assert set(out["组别"]) == {"G1", "G2", "G3", "G4"}
#（注：内容由AI生成）
