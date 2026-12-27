# -*- coding: utf-8 -*-
"""一键复现实验入口。

在仓库根目录执行：
    python run_experiments.py
全部使用公开合成数据，无需真实数据文件，依次运行：
数据校验 → 基准点预测与 DM → 保形区间与滚动原点 → 合同基线双层分解与 Ridge 消融。
"""

import os
import sys
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)

from config.rolling_origin import (
    ORIGINS, RIDGE_ALPHA, ALPHA, SEASONAL_PERIOD, BLOCK_LENGTH, DM_HORIZON,
    TRAIN_END, CAL_END)

import synthetic_data as sd
import data_validation as dv
import baselines as bl
import conformal as cf
import contract_prior as cp
import mlp_model as mm
import hierarchy as hc


def section(title):
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def main():
    # ---------- 0. 合成数据 ----------
    panel = sd.make_synthetic_panel()
    y = sd.enterprise_series(panel)
    print("合成面板:", panel.shape, "| 企业层序列长度:", len(y))

    # ---------- 1. 数据快照与勾稽 ----------
    section("一、数据快照 SHA-256 与会计恒等式勾稽核验")
    report = dv.run_validation(panel, y)
    for k, v in report.items():
        print(f"{k}: {v}")

    # ---------- 2. 基准点预测（切分对齐论文 72/12/18）----------
    section("二、基准点预测与 MASE（测试 M91–M108）")
    train, cal, test = y[6:TRAIN_END], y[TRAIN_END:CAL_END], y[CAL_END:]
    hist = y[:CAL_END]
    methods = {
        "Naive 朴素": (bl.naive_forecast(hist, len(test)), 1),
        "Seasonal Naive 季节朴素": (bl.seasonal_naive_forecast(hist, len(test), SEASONAL_PERIOD), 12),
        "Mean 均值法": (bl.mean_forecast(train, len(test)), 12),
    }
    print("%-24s %10s %10s %10s" % ("方法", "MAE", "WAPE(%)", "MASE"))
    for name, (pred, sp) in methods.items():
        print("%-24s %10.2f %10.2f %10.3f" % (
            name, bl.mae(test, pred), bl.wape(test, pred), bl.mase(test, pred, train, sp)))

    # ---------- 3. DM 检验 ----------
    section("三、Diebold-Mariano 检验（朴素 vs 季节朴素）")
    e_n = test - methods["Naive 朴素"][0]
    e_s = test - methods["Seasonal Naive 季节朴素"][0]
    dm_stat, p_val, verdict = bl.diebold_mariano(e_n, e_s, horizon=DM_HORIZON, loss="absolute")
    print("DM = %.3f | p = %.4f | %s" % (dm_stat, p_val, verdict))

    # ---------- 4. 保形区间 ----------
    section("四、分裂/分块保形区间（目标覆盖率 90%）")
    cal_pred = bl.seasonal_naive_forecast(train, len(cal), SEASONAL_PERIOD)
    test_pred = methods["Seasonal Naive 季节朴素"][0]
    lo_s, hi_s, q_s = cf.split_conformal(test_pred, cal, cal_pred, ALPHA)
    lo_b, hi_b, q_b, nb = cf.block_conformal(test_pred, cal, cal_pred, ALPHA, BLOCK_LENGTH)
    print("分裂：覆盖率 %.1f%% | 宽度 %.2f | 分位数 %.2f" % (
        cf.interval_coverage(test, lo_s, hi_s), cf.average_width(lo_s, hi_s), q_s))
    print("分块：覆盖率 %.1f%% | 宽度 %.2f | 块分位数 %.2f | 块数 %d" % (
        cf.interval_coverage(test, lo_b, hi_b), cf.average_width(lo_b, hi_b), q_b, nb))

    section("五、滚动原点保形评估")
    print(cf.rolling_origin_conformal(
        y, origins=[84, 90, 96, 102], cal_len=12, horizon=3,
        alpha=ALPHA, block_length=BLOCK_LENGTH, period=SEASONAL_PERIOD).to_string(index=False))

    # ---------- 5. 合同基线：双层分解 + Ridge 消融 ----------
    section("六、合同版本化基线与双层偏差分解")
    r, c = cp.aggregate_enterprise(panel)
    c0 = cp.initial_baseline(c)
    cv = cp.versioned_baseline(c, revision_months=(36, 60, 84))
    decomp = cp.two_layer_decomposition(r, c0, cv)
    for k, v in decomp.items():
        print(f"{k}: {v}")

    section("七、Ridge 滚动原点消融 G1–G4（h=1 与 h=3）")
    for h in (1, 3):
        print(f"\n--- 预测步长 h={h} ---")
        print(cp.ridge_ablation(r, c0, cv, ORIGINS, RIDGE_ALPHA, horizon=h).to_string(index=False))

    # ================= 论文一：MLP 基础预测—投影调和—保形校准 =================
    section("八、共享 MLP 基础预测（180 维特征，5 种子 42–46 集成）")
    X, Y, months = mm.build_features(panel)
    Xtr, Ytr, Xcal, Ycal, Xte, Yte = mm.split_by_month(X, Y, months)
    print("特征维度:", X.shape[1], "| 训练/校准/测试:", Xtr.shape[0], Xcal.shape[0], Xte.shape[0])
    models = mm.train_ensemble(Xtr, Ytr)
    base_cal = mm.predict_ensemble(models, Xcal)
    base_test = mm.predict_ensemble(models, Xte)
    S = hc.build_aggregation_matrix()
    print("Base 最大跨层级失配: %.2f" % hc.coherence_error(base_test.mean(axis=0), S))

    section("九、BU/OLS/WLS/MinT-Shrink 调和与企业层精度")
    print("%-16s %12s %14s %14s" % ("方法", "相干误差", "企业层WAPE%", "分层加权WAPE%"))
    tilde_cal, tilde_test = {}, {}
    for method in ("BU", "OLS", "WLS", "MinT"):
        t_cal = hc.reconcile(base_cal, S, Ycal - base_cal, method)
        t_test = hc.reconcile(base_test, S, Ycal - base_cal, method)
        tilde_cal[method], tilde_test[method] = t_cal, t_test
        print("%-16s %12.2f %14.2f %14.2f" % (
            method, hc.coherence_error(t_test.mean(axis=0), S),
            hc.enterprise_wape_series(Yte, t_test),
            hc.level_weighted_wape(Yte.mean(axis=0), t_test.mean(axis=0), 1, 3)))

    section("十、DM 检验（WLS 调和 vs Base，企业层绝对误差）")
    e_base = np.abs(Yte[:, 0] - base_test[:, 0])
    e_wls = np.abs(Yte[:, 0] - tilde_test["WLS"][:, 0])
    for h, name in ((1, "单步 h=1"), (3, "多步 h=3")):
        dm_stat, p_val, verdict = bl.diebold_mariano(
            e_base, e_wls, horizon=h, loss="absolute")
        print("%s: DM = %.3f | p = %.4f | %s" % (name, dm_stat, p_val, verdict))

    section("十一、调和后保形区间与零截断（目标覆盖率 90%）")
    interval = hc.zero_truncated_interval(Ycal, tilde_cal["WLS"],
                                          tilde_test["WLS"], ALPHA)
    for k in ("分位数q", "对称下界均值", "对称平均宽度", "零截断平均宽度"):
        print(f"{k}: {interval[k]:.2f}")
    cov_zero = float(np.mean(
        (Yte[:, 0] >= interval["零截断下界"]) &
        (Yte[:, 0] <= interval["零截断上界"])) * 100.0)
    print("零截断经验覆盖率: %.1f%%" % cov_zero)

    section("十二、MinT 收缩系数 λ 敏感性（企业层 WAPE）")
    for lam in (0.0, 0.25, 0.5, 0.75, 1.0):
        t_test = hc.reconcile(base_test, S, Ycal - base_cal, "MinT", lam=lam)
        print("lambda = %.2f | 企业层 WAPE = %.2f%%" % (
            lam, hc.enterprise_wape_series(Yte, t_test)))

    print("\n全部实验运行结束。")


if __name__ == "__main__":
    main()
