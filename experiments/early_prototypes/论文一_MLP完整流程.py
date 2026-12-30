# -*- coding: utf-8 -*-
"""
论文一完整流程（真实数据，可复现）
层级：1 企业 + 3 项目群 + 60 项目 = 64 节点
流程：共享 MLP 基础预测 -> S 矩阵调和(BU/OLS/WLS/MinT) -> 分裂保形 -> DM 检验
依赖：numpy pandas scipy scikit-learn openpyxl
"""
import math
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from scipy import stats

REAL = ("/home/user/.doubao/agent_mode/workspace/.sessions/841204268537858/"
        "attachments/企业A档60项目9年数据集(6480行)真实数据.xlsx")
L = 6                 # 滞后阶数
SEEDS = [42, 43, 44, 45, 46]
ALPHA = 0.10          # 目标 90% 覆盖
LAM = 0.3             # MinT 收缩系数
TR, CAL, TE = (6, 78), (78, 90), (90, 108)   # 训练/校准/测试 index 区间


# ---------------------------------------------------------------- 数据
def load_hierarchy():
    s4 = pd.read_excel(REAL, sheet_name="4_项目级月度明细面板(6480行)")
    s3 = pd.read_excel(REAL, sheet_name="3_企业层月度汇总(108个月)")
    proj = s4.pivot_table(index="项目编号", columns="月度序号",
                          values="实际经营流入R_t_万元", aggfunc="sum").sort_index()
    P = proj.to_numpy(float)                                  # 60 x 108
    groups = s4["所属项目群"].drop_duplicates().tolist()
    gmap = s4.drop_duplicates("项目编号").set_index("项目编号")["所属项目群"]
    G = np.array([P[np.array(gmap.loc[proj.index] == g)].sum(0) for g in groups])  # 3x108
    E = P.sum(0, keepdims=True)                              # 1 x 108
    Y = np.vstack([E, G, P])                                 # 64 x 108
    e3 = pd.to_numeric(s3["实际经营流入R_t_万元"]).to_numpy(float)
    assert np.allclose(E[0], e3), "企业层与 Sheet3 勾稽失败"
    names = ["企业"] + groups + list(proj.index)
    return Y, names


# ---------------------------------------------------------------- MLP
def _samples(series_std):
    """单条标准化序列 -> (X, y) 滞后样本。"""
    X, y = [], []
    for i in range(L, len(series_std)):
        X.append(series_std[i - L:i][::-1]); y.append(series_std[i])
    return np.array(X), np.array(y)


def fit_shared_mlp(Ystd, seed):
    Xall, yall = [], []
    for n in range(Ystd.shape[0]):
        X, y = _samples(Ystd[n, :TR[1]])
        Xall.append(X); yall.append(y)
    mlp = MLPRegressor(hidden_layer_sizes=(64, 32), activation="relu",
                       alpha=1.0, random_state=seed, max_iter=2000,
                       early_stopping=False)
    mlp.fit(np.vstack(Xall), np.concatenate(yall))
    return mlp


def recursive_forecast(mlp, hist_std, steps):
    """用标准化历史递归预测 steps 步，返回标准化预测。"""
    w = list(hist_std[-L:]); out = []
    for _ in range(steps):
        v = mlp.predict(np.array(w[-L:][::-1]).reshape(1, -1))[0]
        out.append(v); w.append(v)
    return np.array(out)


def base_forecast(Y, seed, lo, hi):
    """返回某种子下 [lo,hi) 区间的基础预测（原始量级，64 x steps）。"""
    mu = Y[:, :TR[1]].mean(1, keepdims=True)
    sd = Y[:, :TR[1]].std(1, keepdims=True); sd[sd == 0] = 1
    Ystd = (Y - mu) / sd
    mlp = fit_shared_mlp(Ystd, seed)
    steps = hi - lo
    B = np.zeros((Y.shape[0], steps))
    for n in range(Y.shape[0]):
        fs = recursive_forecast(mlp, Ystd[n, :lo], steps)
        B[n] = fs * sd[n, 0] + mu[n, 0]
    return B


# ---------------------------------------------------------------- 调和
def build_S():
    s4 = pd.read_excel(REAL, sheet_name="4_项目级月度明细面板(6480行)")
    pids = sorted(s4["项目编号"].unique())
    gmap = s4.set_index("项目编号")["所属项目群"].to_dict()
    groups = sorted(set(gmap.values()))
    S = np.zeros((64, 60))
    S[0, :] = 1.0
    for gi, g in enumerate(groups):
        S[1 + gi] = np.array([gmap[p] == g for p in pids], float)
    S[4:, :] = np.eye(60)
    return S


def reconcile(B, S, W):
    """B:64xT, W:64x64 权重 -> 调和预测。"""
    Wi = np.linalg.pinv(W)
    G = S @ np.linalg.pinv(S.T @ Wi @ S) @ S.T @ Wi
    return G @ B, G


def bu_forecast(B, S):
    out = np.zeros_like(B)
    for t in range(B.shape[1]):
        out[:, t] = S @ B[4:, t]
    return out


# ---------------------------------------------------------------- 保形
def conformal_q(scores):
    n = len(scores); k = min(max(math.ceil((n + 1) * (1 - ALPHA)), 1), n)
    return np.sort(scores)[k - 1]


def dm(err1, err2, h=1):
    n = len(err1)
    d = np.abs(err1) - np.abs(err2); db = d.mean()
    lrv = np.mean((d - db) ** 2)
    for k in range(1, h):
        gk = np.mean((d[k:] - db) * (d[:-k] - db))
        lrv += 2 * (1 - k / h) * gk
    raw = db / math.sqrt(max(lrv, 1e-12) / n)
    corr = (n + 1 - 2 * h + h * (h - 1) / n) / n
    dmstat = raw * math.sqrt(max(corr, 1e-12))
    p = 2 * (1 - stats.t.cdf(abs(dmstat), n - 1))
    return dmstat, p


# ---------------------------------------------------------------- 主流程
def main():
    Y, names = load_hierarchy()
    S = build_S()
    print("层级面板:", Y.shape, "| S:", S.shape)

    # 基础预测：5 种子平均，分别对校准窗与测试窗
    Bcal = np.mean([base_forecast(Y, s, CAL[0], CAL[1]) for s in SEEDS], 0)
    Bte = np.mean([base_forecast(Y, s, TE[0], TE[1]) for s in SEEDS], 0)

    # 训练期 one-step 残差，用于 WLS / MinT 权重
    Btr = np.mean([base_forecast(Y, s, L, TR[1]) for s in SEEDS], 0)
    resid = Y[:, L:TR[1]] - Btr
    var = resid.var(1)
    W_ols = np.eye(64)
    W_wls = np.diag(var + 1e-8)
    Sig = np.cov(resid); Sig = np.atleast_2d(Sig)
    W_mint = LAM * np.diag(np.diag(Sig)) + (1 - LAM) * Sig

    actual_te = Y[:, TE[0]:TE[1]]
    actual_cal = Y[:, CAL[0]:CAL[1]]
    methods = {
        "Base": (Bte, Bcal),
        "Bottom-Up": (bu_forecast(Bte, S), bu_forecast(Bcal, S)),
        "OLS": reconcile(Bte, S, W_ols)[0:1] + reconcile(Bcal, S, W_ols)[0:1],
        "WLS": reconcile(Bte, S, W_wls)[0:1] + reconcile(Bcal, S, W_wls)[0:1],
        "MinT": reconcile(Bte, S, W_mint)[0:1] + reconcile(Bcal, S, W_mint)[0:1],
    }

    def wape(truth, pred):
        return np.sum(np.abs(truth - pred)) / np.sum(np.abs(truth)) * 100

    rows = []
    intervals = {}
    for mname, (Pte, Pcal) in methods.items():
        e0 = actual_te[0]; p0 = Pte[0]
        q = conformal_q(np.abs(actual_cal[0] - Pcal[0]))
        lo, hi = p0 - q, p0 + q
        cov = np.mean((e0 >= lo) & (e0 <= hi)) * 100
        width = hi - lo
        intervals[mname] = (lo, hi)
        rows.append([mname, round(wape(e0, p0), 2), round(np.max(np.abs(
            actual_te - Pte)), 4), round(cov, 1), round(width.mean(), 2), round(q, 2)])

    print("\n%-10s %10s %12s %10s %12s %12s" %
          ("方法", "企业WAPE", "最大相干误差", "覆盖率", "区间宽度", "分位数q"))
    for r in rows:
        print("%-10s %10.2f %12.4f %10.1f %12.2f %12.2f" % tuple(r))

    # 关键：WLS vs Base 的 DM（企业层，测试18点）
    e_base = actual_te[0] - Bte[0]
    e_wls = actual_te[0] - methods["WLS"][0][0]
    dmstat, pval = dm(e_base, e_wls, h=1)
    print("\n【DM 检验：WLS vs Base（企业层, n=18）】 DM=%.4f p=%.4f %s" %
          (dmstat, pval, "显著" if pval < 0.05 else "不显著"))

    # 图3 下界检查（WLS）
    lo_wls, _ = intervals["WLS"]
    print("\nWLS 区间下界最小值: %.2f 万元 (%.4f 亿元)" %
          (lo_wls.min(), lo_wls.min() / 10000))
    print("企业层测试月均: %.2f 万元" % actual_te[0].mean())


if __name__ == "__main__":
    main()
