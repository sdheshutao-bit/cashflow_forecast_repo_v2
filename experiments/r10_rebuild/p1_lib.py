# -*- coding: utf-8 -*-
"""第十轮 P1 统一回测公共库。
数据：主目录 work_review/real_data.xlsx（MD5 c53ebd65...，与锁定附件一致）。
口径：60 项目 x 108 月；Y=企业+3 群+60 项目=64 节点；L=6；
特征与 rebuild_b_full.py 完全一致（R 近 6 月均值、C_{t-1}、R_{t-1}），
目标月 t 的特征只使用 t-1 及更早信息（C 用 t-1，即原点当月已排定基线）。
所有新增实验只在本文件统一切分/指标/调和/检验上进行，避免旧脚本协议混用。
"""
import math
import numpy as np
import pandas as pd

DATA = './work_review/real_data.xlsx'
L = 6
LAM = 0.3
EPS = 1e-6
SEEDS = [42, 43, 44, 45, 46]


def load():
    s4 = pd.read_excel(DATA, sheet_name='4_项目级月度明细面板(6480行)')
    pids = sorted(s4['项目编号'].unique())
    R = s4.pivot_table(index='项目编号', columns='月度序号',
                      values='实际经营流入R_t_万元', aggfunc='sum').loc[pids].to_numpy(float)
    C = s4.pivot_table(index='项目编号', columns='月度序号',
                      values='计划基线回款C_t_万元', aggfunc='sum').loc[pids].to_numpy(float)
    gmap = s4.drop_duplicates('项目编号').set_index('项目编号').loc[pids, '所属项目群'].to_numpy()
    groups = sorted(set(gmap))
    Y = np.vstack([R.sum(0, keepdims=True),
                   np.array([R[gmap == g].sum(0) for g in groups]), R])
    return R, C, Y, groups, gmap, pids


def feature_matrix(R, C):
    rows = []
    for t in range(L, R.shape[1]):
        rows.append(np.concatenate([R[:, t - L:t].mean(1), C[:, t - 1], R[:, t - 1]]))
    return np.array(rows)  # 行 i 对应目标月 t=L+i


def build_S(gmap):
    groups = sorted(set(gmap))
    S = np.zeros((64, 60))
    S[0, :] = 1.0
    for gi, g in enumerate(groups):
        S[1 + gi] = (gmap == g).astype(float)
    S[4:, :] = np.eye(60)
    return S


def reconcile(B, S, W, eps=EPS):
    """B: 64 x n（节点 x 期）。返回调和后 64 x n 与投影矩阵 G。"""
    Wi = np.linalg.pinv(W + eps * np.eye(len(W)))
    P = np.linalg.pinv(S.T @ Wi @ S + eps * np.eye(60)) @ S.T @ Wi
    G = S @ P
    return G @ B, G


def wape(a, p):
    a = np.asarray(a, float)
    p = np.asarray(p, float)
    return float(np.abs(a - p).sum() / np.abs(a).sum() * 100)


def mae(a, p):
    return float(np.abs(np.asarray(a) - np.asarray(p)).mean())


def conformal_q(scores, alpha):
    n = len(scores)
    k = min(max(math.ceil((n + 1) * (1 - alpha)), 1), n)
    return float(np.sort(scores)[k - 1])


def dm_abs(e1, e2, h=1):
    """绝对误差损失 DM，Bartlett HAC（截断 h-1）+ Harvey 小样本修正，t(n-1)。
    d=|e1|-|e2|；d<0 表示方法2误差更小（更优）。"""
    from scipy import stats
    e1 = np.asarray(e1, float)
    e2 = np.asarray(e2, float)
    n = len(e1)
    d = np.abs(e1) - np.abs(e2)
    db = d.mean()
    if h <= 1:
        lrv = np.var(d, ddof=1)
    else:
        lrv = np.mean((d - db) ** 2)
        for k in range(1, h):
            gk = np.mean((d[k:] - db) * (d[:-k] - db))
            lrv += 2 * (1 - k / h) * gk
        lrv = max(lrv, 1e-12)
    raw = db / math.sqrt(max(lrv, 1e-12) / n)
    corr = (n + 1 - 2 * h + h * (h - 1) / n) / n
    stat = raw * math.sqrt(max(corr, 1e-12))
    p = 2 * (1 - stats.t.cdf(abs(stat), n - 1))
    return float(stat), float(p)


def node_wape_by_level(Y_te, P_te):
    """Y_te/P_te: n x 64。返回企业/群/项目三层汇总 WAPE。"""
    ent = wape(Y_te[:, 0], P_te[:, 0])
    grp = wape(Y_te[:, 1:4].ravel(), P_te[:, 1:4].ravel())
    proj = wape(Y_te[:, 4:].ravel(), P_te[:, 4:].ravel())
    return ent, grp, proj


def max_coherence(P):
    """P: n x 64。企业 - 三群之和 的最大绝对失配。"""
    return float(np.max(np.abs(P[:, 0] - P[:, 1:4].sum(1))))
