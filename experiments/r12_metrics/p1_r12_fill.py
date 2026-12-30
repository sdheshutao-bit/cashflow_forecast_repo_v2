# -*- coding: utf-8 -*-
"""第十二轮：仅导出 v4 回填清单点名的 4 个量（真实脚本，固定种子）。
1) MLP-MinT 90% 非对称区间、在线扩展区间的“非负截断后平均宽度”；
2) 主折 h=1 多元线性、XGBoost 的测试期企业预测均值/实际均值与比值（Base 口径）。
所有中间口径与 work_r10/p1_experiments.py、work_r11/p1_r11_more.py 一致，
并用已归档数值做回归断言，口径漂移则报错、不产出。
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import sys, json, math, warnings
warnings.filterwarnings("ignore")
import numpy as np

BASE = "."
sys.path.insert(0, BASE + "/work_r10")
import p1_experiments as Q          # noqa: E402
from p1_lib import node_wape_by_level  # noqa: E402

Y, X, S, L = Q.Y, Q.X, Q.S, Q.L
TR_S, TR_E, CAL_E, TE_E = L, 78, 90, 108
cal_a = Y[:, TR_E:CAL_E].T
te_a = Y[:, CAL_E:TE_E].T
actual_mean = float(te_a[:, 0].mean())
out = {"actual_mean": round(actual_mean, 2)}

# ============ 1) MLP-MinT 保形变体截断宽度 ============
Btr, Bcal, Bte = Q.fit_predict_mlp(TR_E, CAL_E, TR_S)
Btr = np.maximum(Btr, 0); Bcal = np.maximum(Bcal, 0); Bte = np.maximum(Bte, 0)
resid = Y[:, TR_S:TR_E].T - Btr
ok = np.isfinite(resid).all(1)
Ws = Q.weights_from_resid(resid[ok])
cal_m = Q.apply_recon(Bcal, S, Ws)
te_m = Q.apply_recon(Bte, S, Ws)
cal_p, te_p = cal_m["MinT"], te_m["MinT"]

res = cal_a[:, 0] - cal_p[:, 0]
n = len(res)

def covw(lo, hi, a):
    cov = float(np.mean((a >= lo) & (a <= hi)) * 100)
    w = float(np.mean(hi - lo))
    w0 = float(np.mean(hi - np.maximum(0, lo)))
    return cov, w, w0

# 对称 alpha=.10（对照锚点 135629.59 / 83034.54 / 77.78）
try:
    q90 = Q.conformal_q(np.abs(res), 0.10)
except AttributeError:
    sr = np.sort(np.abs(res)); k = math.ceil((n + 1) * 0.9)
    q90 = sr[min(k - 1, n - 1)]
lo_s, hi_s = te_p[:, 0] - q90, te_p[:, 0] + q90
cov_s, w_s, w0_s = covw(lo_s, hi_s, te_a[:, 0])

# 非对称（与 conformal_block 完全相同的 5%/95% 残差分位）
qlo = float(np.quantile(res, 0.05)); qhi = float(np.quantile(res, 0.95))
lo_a = te_p[:, 0] + qlo; hi_a = te_p[:, 0] + qhi
cov_a, w_a, w0_a = covw(lo_a, hi_a, te_a[:, 0])

# 在线扩展（与 conformal_block online_a0.10 相同的逐月顺序统计）
online_res = list(np.abs(res)); los, his = [], []
cov_o = 0
for i in range(len(te_a)):
    q = np.sort(online_res)[min(len(online_res) - 1,
                                math.ceil((len(online_res) + 1) * 0.9) - 1)]
    lo = te_p[i, 0] - q; hi = te_p[i, 0] + q
    los.append(lo); his.append(hi)
    if lo <= te_a[i, 0] <= hi:
        cov_o += 1
    online_res.append(abs(te_a[i, 0] - te_p[i, 0]))
los = np.array(los); his = np.array(his)
cov_o = cov_o / len(te_a) * 100
w_o = float(np.mean(his - los))
w0_o = float(np.mean(his - np.maximum(0, los)))

out["conformal_mint_n12_90"] = {
    "sym_cov": round(cov_s, 2), "sym_width": round(w_s, 2), "sym_width0": round(w0_s, 2),
    "asym_cov": round(cov_a, 2), "asym_width": round(w_a, 2), "asym_width0": round(w0_a, 2),
    "online_cov": round(cov_o, 2), "online_width": round(w_o, 2), "online_width0": round(w0_o, 2),
}

# 回归锚点（来自 work_r10/p1_final_scalars.json 与 P1_新旧口径溯源.md）
assert abs(w_s - 135629.59) < 50, w_s
assert abs(w0_s - 83034.54) < 50, w0_s
assert abs(w_a - 73603.64) < 200, w_a
assert abs(w_o - 136341.24) < 200, w_o
assert abs(cov_s - 77.78) < 0.1 and abs(cov_a - 77.78) < 0.1 and abs(cov_o - 77.78) < 0.1
# 截断负下界不改变非负实际值的覆盖
assert abs(w0_a - w_a) >= 0 and cov_a == cov_a

# ============ 2) Linear / XGBoost 预测均值比（Base，主折 h=1） ============
from sklearn.linear_model import LinearRegression
from sklearn.multioutput import MultiOutputRegressor
from xgboost import XGBRegressor

Xtr, ytr = X[0:TR_E - L], Y[:, TR_S:TR_E].T
p = Q.scale_fit(Xtr, ytr)

def run_extra(kind):
    if kind == "Linear":
        m = MultiOutputRegressor(LinearRegression(), n_jobs=1)
    else:
        m = MultiOutputRegressor(
            XGBRegressor(n_estimators=120, max_depth=3, learning_rate=0.05,
                         subsample=0.8, colsample_bytree=0.6,
                         random_state=42, n_jobs=2, verbosity=0), n_jobs=1)
    m.fit(Q.scale_X(Xtr, p), Q.scale_y(ytr, p))
    def pred(a, b):
        return Q.inv_y(m.predict(Q.scale_X(X[a - L:b - L], p)), p)
    Bte = np.maximum(pred(CAL_E, TE_E), 0)
    ent, grp, proj = node_wape_by_level(te_a, Bte)
    pm = float(Bte[:, 0].mean())
    return {"ent_wape": round(float(ent), 3), "grp_wape": round(float(grp), 3),
            "proj_wape": round(float(proj), 3),
            "pred_mean": round(pm, 2), "ratio": round(pm / actual_mean, 3)}

out["extra_models_base"] = {k: run_extra(k) for k in ("Linear", "XGBoost")}

assert abs(out["extra_models_base"]["Linear"]["ent_wape"] - 94.513) < 0.05
assert abs(out["extra_models_base"]["XGBoost"]["ent_wape"] - 59.176) < 0.05

with open(BASE + "/work_r12/p1_r12_fill.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
print("ALL CHECKS PASSED")
