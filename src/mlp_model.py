# -*- coding: utf-8 -*-
"""共享双隐层 MLP 基础预测器。

对应论文《分层现金流预测的一致性调和方法研究》第三节：
- 输入：每个预测月对 60 个项目各取 3 个滞后特征（回溯 L=6 的平均流入、
  上期合同基线 C、上期实际流入 R），横向拼接为 180 维向量；
- 网络：64–32 双隐层、ReLU、L2 权重衰减 α=1.0，输出 64 个节点基础预测；
- 在种子 42–46 下分别训练，预测取均值。
按论文设定，输入不做项目规模归一化，也不含季节哑变量。
"""

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor

LOOKBACK = 6
SEEDS = (42, 43, 44, 45, 46)
HIDDEN = (64, 32)
L2_ALPHA = 1.0


def pivot_matrices(panel):
    """把面板透视为 R、C 月×项目矩阵，项目按编号排序。"""
    r = panel.pivot(index="月度序号", columns="项目编号",
                    values="实际经营流入R").sort_index()
    c = panel.pivot(index="月度序号", columns="项目编号",
                    values="计划基线回款C").sort_index()
    return r.to_numpy(float), c.to_numpy(float), list(r.columns)


def build_features(panel, lookback=LOOKBACK):
    """构造逐月特征矩阵 X 与节点目标矩阵 Y。

    返回 X (n−L, 60×3)、Y (n−L, 64)、月份索引数组。
    """
    from hierarchy import build_aggregation_matrix
    R, C, _ = pivot_matrices(panel)
    S = build_aggregation_matrix()
    n_months, n_projects = R.shape
    X, Y, months = [], [], []
    for t in range(lookback, n_months):
        feat = []
        for j in range(n_projects):
            feat.append(R[t - lookback:t, j].mean())   # 回溯 L=6 平均流入
            feat.append(C[t - 1, j])                   # 上期合同基线
            feat.append(R[t - 1, j])                   # 上期实际流入
        X.append(feat)
        Y.append(S @ R[t, :])
        months.append(t)
    return np.array(X), np.array(Y), np.array(months)


def split_by_month(X, Y, months, train_end=78, cal_end=90):
    """按论文口径切分训练（M7–M78）/校准（M79–M90）/测试（M91–M108）。

    月份索引为 0-based，months 存的是预测月索引；M78 对应索引 77。
    """
    train_m = months < train_end
    cal_m = (months >= train_end) & (months < cal_end)
    test_m = months >= cal_end
    return (X[train_m], Y[train_m], X[cal_m], Y[cal_m],
            X[test_m], Y[test_m])


def train_ensemble(X_train, y_train, seeds=SEEDS, max_iter=2000):
    """训练多个随机种子的共享 MLP，返回模型列表。"""
    models = []
    for seed in seeds:
        mlp = MLPRegressor(hidden_layer_sizes=HIDDEN, activation="relu",
                           alpha=L2_ALPHA, random_state=seed,
                           max_iter=max_iter, early_stopping=False)
        mlp.fit(X_train, y_train)
        models.append(mlp)
    return models


def predict_ensemble(models, X):
    """各模型预测后取均值。"""
    preds = np.array([m.predict(X) for m in models])
    return preds.mean(axis=0)
