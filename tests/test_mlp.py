# -*- coding: utf-8 -*-
"""MLP 特征构造与集成单元测试（测试中仅用单种子、少迭代以控制耗时）。"""

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import synthetic_data as sd
import mlp_model as mm


def test_feature_and_target_shapes():
    panel = sd.make_synthetic_panel()
    X, Y, months = mm.build_features(panel)
    # 102 个有效窗口，180 维特征，64 节点目标
    assert X.shape == (102, 180)
    assert Y.shape == (102, 64)
    assert len(months) == 102
    assert months[0] == 6 and months[-1] == 107


def test_split_lengths():
    panel = sd.make_synthetic_panel()
    X, Y, months = mm.build_features(panel)
    Xtr, Ytr, Xcal, Ycal, Xte, Yte = mm.split_by_month(X, Y, months)
    assert len(Xtr) == 72 and len(Xcal) == 12 and len(Xte) == 18


def test_ensemble_train_predict():
    panel = sd.make_synthetic_panel()
    X, Y, months = mm.build_features(panel)
    Xtr, Ytr, Xcal, Ycal, Xte, Yte = mm.split_by_month(X, Y, months)
    models = mm.train_ensemble(Xtr, Ytr, seeds=(42,), max_iter=50)
    pred = mm.predict_ensemble(models, Xte)
    assert pred.shape == (18, 64)
    assert np.all(np.isfinite(pred))
