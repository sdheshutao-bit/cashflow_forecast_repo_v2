# -*- coding: utf-8 -*-
"""P1 MinT/WLS 权重尺度与收缩稳健性诊断（只读数据，不改主结果）。
目的：区分“小样本协方差估计的真实适用边界”与“绝对正则常数导致的数值病态”。
对 Naive/Ridge/MLP 主折，比较 OLS、旧 WLS/MinT、方差地板、相关阵收缩、Ledoit-Wolf。
"""
import numpy as np
from sklearn.covariance import LedoitWolf
import p1_experiments as E

Y, S, N, L = E.Y, E.S, E.N, E.L
TR0, TR1, CAL1, TE1 = 6, 78, 90, 108
te_a = Y[:, CAL1:TE1].T


def wape(a, p, nodes):
    a = a[:, nodes]; p = p[:, nodes]
    return float(np.abs(a - p).sum() / np.abs(a).sum() * 100)


def ent_proj(H):
    ent = wape(te_a, H, [0])
    proj = wape(te_a, H, list(range(4, 64)))
    coh = float(np.max(np.abs(H - (S @ H[:, 4:].T).T)))
    return ent, proj, coh


def reconcile_w(B, W, rcond=1e-10):
    Wi = np.linalg.pinv(W, rcond=rcond)
    G = S.T @ Wi @ S
    P = np.linalg.pinv(G, rcond=rcond) @ S.T @ Wi
    H = S @ P @ B.T          # 还原为全部 64 个层级节点
    return H.T


def get_preds(kind):
    if kind == "Naive":
        Btr = E.naive_pred(TR0, TR1, 1)
        Bte = E.naive_pred(CAL1, TE1, 1)
    elif kind == "Ridge":
        Btr, _, Bte = E.fit_predict_sklearn("Ridge", TR1, CAL1, TR0)
    elif kind == "MLP":
        Btr, _, Bte = E.fit_predict_mlp(TR1, CAL1, TR0, E.SEEDS)
    else:
        raise ValueError(kind)
    Btr = np.maximum(Btr, 0); Bte = np.maximum(Bte, 0)
    return Btr, Bte


def weight_variants(resid):
    d = resid.var(0)
    Sig = np.atleast_2d(np.cov(resid, rowvar=False))
    med = float(np.median(d[d > 0])) if np.any(d > 0) else 1.0
    floor = 1e-3 * med
    out = {}
    out["OLS(I)"] = np.eye(N)
    out["old_WLS"] = np.diag(d + 1e-8)
    out["old_MinT.3"] = 0.3 * np.diag(np.diag(Sig)) + 0.7 * Sig
    # 相对方差地板 + 对角
    df = np.maximum(d, floor)
    out["floor_diag"] = np.diag(df)
    # 相关阵收缩（尺度无关），lambda 网格
    D = np.sqrt(df)
    C = (Sig / np.outer(D, D))
    C = np.clip(C, -1, 1)
    for lam in (0.1, 0.3, 0.5, 0.8, 1.0):
        Cs = (1 - lam) * C + lam * np.eye(N)
        out[f"corr_shrink{lam}"] = np.outer(D, D) * Cs
    # Ledoit-Wolf 收缩协方差
    lw_sh = None
    try:
        lw = LedoitWolf().fit(resid)
        out["ledoit_wolf"] = lw.covariance_
        lw_sh = float(lw.shrinkage_)
    except Exception as e:
        print("LW fail", e)
    return out, d, med, lw_sh


def main():
    for kind in ("Naive", "Ridge", "MLP"):
        Btr, Bte = get_preds(kind)
        resid = Y[:, TR0:TR1].T - Btr
        ok = np.isfinite(resid).all(1)
        resid = resid[ok]
        variants, d, med, lw_sh = weight_variants(resid)
        print(f"\n===== {kind} =====")
        print(f" resid n={resid.shape[0]} 企业var={d[0]:.3e} "
              f"项目var中位={np.median(d[4:]):.3e} 最小5个={np.sort(d[4:])[:5]} "
              f"近零(<1e-4中位)节点数={int((d < 1e-4*med).sum())}")
        base_ent, base_proj, _ = ent_proj(Bte)
        print(f" Base            ent={base_ent:6.2f} proj={base_proj:6.2f}")
        for name, W in variants.items():
            if W is None:
                continue
            try:
                H = reconcile_w(Bte, W)
                ent, proj, coh = ent_proj(H)
                cond = np.linalg.cond(W)
                extra = f" shrink={lw_sh:.3f}" if name == "ledoit_wolf" else ""
                print(f" {name:14s} ent={ent:6.2f} proj={proj:6.2f} coh={coh:.1e} cond={cond:.2e}{extra}")
            except Exception as e:
                print(f" {name:14s} FAIL {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
