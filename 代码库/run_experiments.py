# -*- coding: utf-8 -*-
"""一键复现实验入口。

在仓库根目录执行：
    python run_experiments.py
全部使用公开合成数据，无需真实数据文件，依次运行：
数据校验 → 基准点预测与 DM → 保形区间与滚动原点 → 合同基线双层分解与 Ridge 消融。
"""

import os
import sys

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

    print("\n全部实验运行结束。")


if __name__ == "__main__":
    main()
#（注：内容由AI生成）
