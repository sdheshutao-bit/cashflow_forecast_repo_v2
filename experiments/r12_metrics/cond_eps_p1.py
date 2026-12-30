# -*- coding: utf-8 -*-
"""审稿补充复算（调和篇）：
1) MinT 样本协方差(72训练残差,64节点)与 0.3 对角收缩矩阵的条件数/最小特征值/秩；
2) 数值正则 EPS=1e-8/1e-6/1e-4 对 WLS/MinT 企业WAPE、最大相干误差、覆盖率、零截断宽度的影响。
严格复用 rebuild_b_full 的数据、特征、MLP种子、切分、保形分位与调和公式，不改变论文既有口径。
"""
import sys, json
import numpy as np

SRC = '/home/user/Doubao/chats/841204268537858/rebuild_1226'
sys.path.insert(0, SRC)
import rebuild_b_full as B  # noqa: E402

# 使用当前会话 MD5 一致的真实台账（原模块写死 8412 附件路径，二者相同）
B.REAL = './work_review/real_data.xlsx'

R, C, Y, groups, gmap, pids = B.load()
X = B.feature_matrix(R, C)
S = B.build_S(gmap, pids)

L, TR_END, CAL_END = B.L, B.TR_END, B.CAL_END
Xtr = X[:TR_END - L]
ytr = Y[:, L:TR_END].T
xmu, xsd = Xtr.mean(0), Xtr.std(0); xsd[xsd == 0] = 1
ymu, ysd = ytr.mean(0), ytr.std(0); ysd[ysd == 0] = 1
Xtr_n = (Xtr - xmu) / xsd
ytr_n = (ytr - ymu) / ysd

from sklearn.neural_network import MLPRegressor  # noqa: E402


def predict(seg_X):
    out = []
    for sd in B.SEEDS:
        mlp = MLPRegressor(hidden_layer_sizes=(64, 32), activation='relu',
                           alpha=1.0, random_state=sd, max_iter=3000).fit(Xtr_n, ytr_n)
        out.append(mlp.predict((seg_X - xmu) / xsd) * ysd + ymu)
    return np.mean(out, 0)


Btr = predict(Xtr)
Bcal = predict(X[TR_END - L:CAL_END - L])
Bte = predict(X[CAL_END - L:])

resid = ytr - Btr                       # 72 x 64 训练残差
Sig = np.atleast_2d(np.cov(resid, rowvar=False))
D = np.diag(np.diag(Sig))
W_mint = B.LAM * D + (1 - B.LAM) * Sig
W_wls = np.diag(resid.var(0) + 1e-8)

actual_te = Y[:, CAL_END:].T
actual_cal = Y[:, TR_END:CAL_END].T


def reconcile_eps(Bm, W, eps):
    Wi = np.linalg.pinv(W + eps * np.eye(len(W)))
    P = np.linalg.pinv(S.T @ Wi @ S + eps * np.eye(60)) @ S.T @ Wi
    G = S @ P
    return G @ Bm


def wape(a, p):
    return np.sum(np.abs(a - p)) / np.sum(np.abs(a)) * 100


def cond_info(M):
    ev = np.linalg.eigvalsh((M + M.T) / 2)
    return {
        'cond_svd': float(np.linalg.cond(M)),
        'eig_min': float(ev.min()),
        'eig_max': float(ev.max()),
        'rank': int(np.linalg.matrix_rank(M)),
    }


out = {
    'n_train_resid': int(resid.shape[0]),
    'n_nodes': int(resid.shape[1]),
    'sample_cov': cond_info(Sig),
    'shrink_mint_lam0.3': cond_info(W_mint),
    'eps_grid': {},
}

for eps in [1e-8, 1e-6, 1e-4]:
    row = {}
    for name, W in [('WLS', W_wls), ('MinT', W_mint)]:
        Pte = reconcile_eps(Bte.T, W, eps).T
        Pcal = reconcile_eps(Bcal.T, W, eps).T
        p0, a0 = Pte[:, 0], actual_te[:, 0]
        pc0, ac0 = Pcal[:, 0], actual_cal[:, 0]
        q = B.conformal_q(np.abs(ac0 - pc0))
        lo, hi = p0 - q, p0 + q
        cov = float(np.mean((a0 >= lo) & (a0 <= hi)) * 100)
        lo0 = np.maximum(0, lo)
        width0 = float(np.mean(hi - lo0))
        maxerr = float(np.max(np.abs(Pte[:, 0] - Pte[:, 1:4].sum(1))))
        row[name] = {
            'wape': round(float(wape(a0, p0)), 4),
            'max_coh_err': maxerr,
            'coverage': cov,
            'zero_width': round(width0, 2),
            'q': round(float(q), 2),
        }
    out['eps_grid'][f'{eps:.0e}'] = row

# Base 对照（不调和）
p0 = Bte[:, 0]
out['Base'] = {'wape': round(float(wape(actual_te[:, 0], p0)), 4)}

with open('./work_final/p1_condition_eps.json', 'w') as f:
    json.dump(out, f, ensure_ascii=False, indent=2)

print(json.dumps(out, ensure_ascii=False, indent=2))
print('\n对照已归档: WLS WAPE=72.63 cov=77.8 zero_width=82646.07; Base WAPE=72.69')
