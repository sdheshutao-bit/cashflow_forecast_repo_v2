# -*- coding: utf-8 -*-
"""
=========================================================================
小论文补充实验：朴素基准 / MASE / Diebold-Mariano 检验 / 分块保形校准
=========================================================================

【这份脚本做什么】
1. 朴素(naive)、季节朴素(seasonal naive)、均值法三类基准的多步预测；
2. 计算 MAE、WAPE、MASE（含训练期 in-sample 缩放分母）；
3. Diebold-Mariano 检验（含多步 HAC 长期方差与 Harvey 小样本修正）；
4. 分裂保形(Split Conformal)与分块保形(Block Conformal)区间，
   并给出滚动原点(Rolling-Origin)评估，报告覆盖率与区间宽度。

【运行环境】只依赖三个常见库，安装命令：
    pip install numpy pandas scipy
读取 Excel 另需：pip install openpyxl

【怎么换成你自己的数据】
    见 main() 中“第 0 步”，把 USE_DEMO 改为 False，
    并把 FILE_PATH / 列名改成你的 CSV 或 Excel。
    暂时没有数据也能直接运行：脚本会生成带趋势、季节、
    异方差和尾部漂移的合成月度序列，完整演示全部流程。

【两个会在结果里看到、且属正常的现象】
    A. 校准点很少(如12个)且目标覆盖率较高(90%)时，保形分位数会
       落到“最大残差”，分裂与分块结果可能相同——这是有限样本的
       数学必然，不是代码错误；扩大校准样本后两者才会分化。
    B. 若测试期相对校准期发生分布漂移，固定保形区间会欠覆盖，
       这正说明需要滚动校准或自适应保形(ACI)。
=========================================================================
"""

import math
import numpy as np
import pandas as pd
from scipy import stats


# =========================================================================
# 第 0 部分：数据加载
# =========================================================================
def load_series(file_path, column, is_excel=False):
    """从 CSV / Excel 读取一列数值，返回一维 numpy 数组（缺失值向前填充）。"""
    df = pd.read_excel(file_path) if is_excel else pd.read_csv(file_path)
    s = pd.to_numeric(df[column], errors="coerce").ffill()
    return s.to_numpy(dtype=float)


def load_real_enterprise(file_path, sheet_name="3_企业层月度汇总(108个月)",
                         column="实际经营流入R_t_万元"):
    """读取真实数据集的企业层月度汇总，返回 108 个月的一维 numpy 数组。

    真实 Excel 含 4 个 sheet，企业层时间序列在 Sheet3；
    项目级面板（Sheet4）按“月度序号”分组求和后与该列完全一致（勾稽差异为 0）。
    """
    df = pd.read_excel(file_path, sheet_name=sheet_name)
    s = pd.to_numeric(df[column], errors="coerce").ffill()
    return s.to_numpy(dtype=float)


def make_demo_series(n=108, period=12, seed=42):
    """生成 108 个月的合成企业层现金流：趋势 + 季节 + 异方差噪声 + 尾部抬升。"""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    trend = 3000 + 26 * t                                  # 缓慢上升趋势
    seasonal = 900 * np.sin(2 * math.pi * t / period)      # 年度季节
    vol = 400 + 6 * t                                      # 波动率随时间增大
    noise = rng.normal(0, 1, n) * vol
    y = trend + seasonal + noise
    y[90:] += 1200                                         # 模拟尾部回款集中漂移
    return y


# =========================================================================
# 第 1 部分：点预测基准
# =========================================================================
def naive_forecast(history, h):
    """朴素预测：未来 h 步都等于最近一个观测。"""
    return np.repeat(history[-1], h)


def seasonal_naive_forecast(history, h, period=12):
    """季节朴素：未来第 k 步等于上一周期同一位置（月度 period=12）。"""
    out = []
    for k in range(1, h + 1):
        idx = len(history) - period + ((k - 1) % period)
        out.append(history[idx])
    return np.array(out)


def mean_forecast(history, h):
    """均值法基准：未来 h 步等于训练期均值。"""
    return np.repeat(history.mean(), h)


# =========================================================================
# 第 2 部分：评价指标
# =========================================================================
def mae(y_true, y_pred):
    return float(np.mean(np.abs(y_true - y_pred)))


def wape(y_true, y_pred):
    """加权绝对百分比误差（分母为实际值绝对值之和，避免除零）。"""
    return float(np.sum(np.abs(y_true - y_pred)) / np.sum(np.abs(y_true)) * 100.0)


def in_sample_naive_mae(train, seasonal_period=1):
    """训练期 in-sample 基准 MAE，作为 MASE 缩放分母。
    seasonal_period=1 用普通 naive，=12 用季节 naive。"""
    errors = train[seasonal_period:] - train[:-seasonal_period]
    return float(np.mean(np.abs(errors)))


def mase(y_true, y_pred, train, seasonal_period=1):
    """MASE = 测试集 MAE / 训练期 in-sample 基准 MAE。
    <1 优于对应朴素基准，>1 尚未跑赢。"""
    return mae(y_true, y_pred) / in_sample_naive_mae(train, seasonal_period)


def interval_coverage(y_true, lower, upper):
    """区间实际覆盖率（百分比）。"""
    return float(np.mean((y_true >= lower) & (y_true <= upper)) * 100.0)


def average_width(lower, upper):
    return float(np.mean(upper - lower))


# =========================================================================
# 第 3 部分：Diebold-Mariano 检验（Harvey 小样本修正）
# =========================================================================
def diebold_mariano(err1, err2, horizon=1, loss="squared"):
    """
    比较两种预测方法的精度。
      err1, err2 : 两方法在同一测试区间的误差数组
      horizon    : 预测步长 h，决定 HAC 截断滞后 (h-1)
      loss       : "squared" 平方误差，或 "absolute" 绝对误差
    返回 (dm_stat, p_value, 结论)；原假设 H0：两方法精度相同。
    """
    err1, err2 = np.asarray(err1), np.asarray(err2)
    n = len(err1)
    if loss == "absolute":
        d = np.abs(err1) - np.abs(err2)
    else:
        d = err1 ** 2 - err2 ** 2
    d_bar = d.mean()

    # HAC 长期方差：gamma0 + 2*sum(gamma_k)，Bartlett 权重，截断到 horizon-1
    gamma0 = np.mean((d - d_bar) ** 2)
    lrv = gamma0
    for k in range(1, horizon):
        gamma_k = np.mean((d[k:] - d_bar) * (d[:-k] - d_bar))
        lrv += 2.0 * (1.0 - k / horizon) * gamma_k
    lrv = max(lrv, 1e-12)

    dm_raw = d_bar / math.sqrt(lrv / n)
    correction = (n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n
    dm_stat = dm_raw * math.sqrt(max(correction, 1e-12))
    p_value = 2.0 * (1.0 - stats.t.cdf(abs(dm_stat), df=n - 1))
    verdict = "拒绝H0，精度差异显著" if p_value < 0.05 else "不能拒绝H0，差异不显著"
    return float(dm_stat), float(p_value), verdict


# =========================================================================
# 第 4 部分：保形预测区间
# =========================================================================
def conformal_quantile(scores, alpha):
    """有限样本修正的保形分位数：k=ceil((n+1)(1-alpha))，取第 k 个次序统计量。"""
    n = len(scores)
    order = np.sort(np.asarray(scores))
    k = min(max(math.ceil((n + 1) * (1 - alpha)), 1), n)
    return float(order[k - 1])


def split_conformal(point_pred, cal_actual, cal_pred, alpha=0.10):
    """分裂保形：校准集绝对残差作为非一致性得分。返回 (下界, 上界, 分位数)。"""
    q = conformal_quantile(np.abs(cal_actual - cal_pred), alpha)
    return point_pred - q, point_pred + q, q


def block_conformal(point_pred, cal_actual, cal_pred, alpha=0.10, block_length=3):
    """分块保形（处理时序相关的保守方案）：
    校准期切成不重叠连续块，每块取“块内最大绝对残差”为块得分，
    再对块得分取保形分位数；块内依赖被整体保留。
    返回 (下界, 上界, 块分位数, 块数)。"""
    resid = np.abs(cal_actual - cal_pred)
    n_blocks = len(resid) // block_length
    block_scores = [resid[i * block_length:(i + 1) * block_length].max()
                    for i in range(n_blocks)]
    q = conformal_quantile(block_scores, alpha)
    return point_pred - q, point_pred + q, q, n_blocks


def rolling_origin_conformal(series, origins, cal_len=12, horizon=3,
                             alpha=0.10, block_length=3, period=12):
    """滚动原点评估：每个原点只用其之前数据，预测之后 horizon 步，
    分别用分裂与分块保形，汇总覆盖率与平均宽度。
    点预测器这里用季节朴素，实际使用时可整体替换为你的 MLP/Ridge 预测数组。"""
    rows = []
    for origin in origins:
        train = series[:origin - cal_len]
        cal = series[origin - cal_len:origin]
        test = series[origin:origin + horizon]

        cal_pred = seasonal_naive_forecast(train, cal_len, period)
        test_pred = seasonal_naive_forecast(series[:origin], horizon, period)

        lo_s, hi_s, _ = split_conformal(test_pred, cal, cal_pred, alpha)
        lo_b, hi_b, _, nb = block_conformal(
            test_pred, cal, cal_pred, alpha, block_length)

        rows.append({
            "原点": origin,
            "分裂覆盖率%": interval_coverage(test, lo_s, hi_s),
            "分裂宽度": round(average_width(lo_s, hi_s), 2),
            "分块覆盖率%": interval_coverage(test, lo_b, hi_b),
            "分块宽度": round(average_width(lo_b, hi_b), 2),
            "块数": nb,
        })
    return pd.DataFrame(rows)


# =========================================================================
# 主流程：开箱即跑的完整演示
# =========================================================================
def main():
    # ---- 第 0 步：数据开关 ----
    # USE_DEMO=True  : 用合成序列演示，无需任何外部文件，切分 72/12/24；
    # USE_DEMO=False : 读取真实 Excel 的企业层月度汇总，切分 72/12/18（前 6 月用于回溯）。
    USE_DEMO = False
    REAL_FILE = ("/home/user/.doubao/agent_mode/workspace/.sessions/841204268537858/"
                 "attachments/企业A档60项目9年数据集(6480行)真实数据.xlsx")

    if USE_DEMO:
        y = make_demo_series()
        # 合成演示：训练 72 / 校准 12 / 测试 24，预测原点为 84
        train, cal, test = y[:72], y[72:84], y[84:108]
        origin = 84
    else:
        y = load_real_enterprise(REAL_FILE)
        # 与论文口径一致：前 6 个月供 L=6 回溯；训练 72(M7-78) / 校准 12(M79-90) / 测试 18(M91-108)
        train, cal, test = y[6:78], y[78:90], y[90:108]
        origin = 90

    h, alpha, period = len(test), 0.10, 12

    print("=" * 72)
    print("数据切分：训练 %d 个月 | 校准 %d 个月 | 测试 %d 个月 | 预测原点 %d"
          % (len(train), len(cal), len(test), origin))
    print("=" * 72)

    # ---- 第 1 步：三类基准点预测（历史只取到预测原点，杜绝未来信息）----
    hist = y[:origin]
    methods = {
        "Naive 朴素": (naive_forecast(hist, h), 1),
        "Seasonal Naive 季节朴素": (seasonal_naive_forecast(hist, h, period), 12),
        "Mean 均值法": (mean_forecast(train, h), 12),
    }
    print("\n【点预测精度对比】")
    print("%-26s %10s %10s %10s" % ("方法", "MAE", "WAPE(%)", "MASE"))
    for name, (pred, sp) in methods.items():
        print("%-26s %10.2f %10.2f %10.3f"
              % (name, mae(test, pred), wape(test, pred),
                 mase(test, pred, train, sp)))

    # ---- 第 2 步：DM 检验（朴素 vs 季节朴素）----
    err_naive = test - methods["Naive 朴素"][0]
    err_season = test - methods["Seasonal Naive 季节朴素"][0]
    dm_stat, p_val, verdict = diebold_mariano(
        err_naive, err_season, horizon=3, loss="absolute")
    print("\n【Diebold-Mariano 检验：朴素 vs 季节朴素】")
    print("DM 统计量 = %.3f | p 值 = %.4f | %s" % (dm_stat, p_val, verdict))

    # ---- 第 3 步：分裂 vs 分块保形（以季节朴素为点预测器）----
    cal_pred = seasonal_naive_forecast(train, len(cal), period)
    test_pred = methods["Seasonal Naive 季节朴素"][0]
    lo_s, hi_s, q_s = split_conformal(test_pred, cal, cal_pred, alpha)
    lo_b, hi_b, q_b, nb = block_conformal(
        test_pred, cal, cal_pred, alpha, block_length=3)

    print("\n【保形区间对比（目标覆盖率 90%）】")
    print("分裂保形：覆盖率 %5.1f%% | 平均宽度 %12.2f | 分位数 %.2f"
          % (interval_coverage(test, lo_s, hi_s),
             average_width(lo_s, hi_s), q_s))
    print("分块保形：覆盖率 %5.1f%% | 平均宽度 %12.2f | 块分位数 %.2f | 块数 %d"
          % (interval_coverage(test, lo_b, hi_b),
             average_width(lo_b, hi_b), q_b, nb))
    print("说明：12 个校准点的 90% 分位即最大残差，故两者数值相同；")
    if interval_coverage(test, lo_s, hi_s) < 90:
        print("      覆盖率低于 90% 反映测试期相对校准期存在分布漂移。")
    else:
        print("      覆盖率达 100% 但区间宽度远大于月均量级，区间偏保守，")
        print("      印证异方差与尾部漂移，需引入 ACI 或滚动校准以收窄宽度。")

    # ---- 第 4 步：滚动原点评估 ----
    ro = rolling_origin_conformal(
        y, origins=[84, 90, 96, 102], cal_len=12, horizon=3,
        alpha=alpha, block_length=3, period=period)
    print("\n【滚动原点保形评估】")
    print(ro.to_string(index=False))


if __name__ == "__main__":
    main()
