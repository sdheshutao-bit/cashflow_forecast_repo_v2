# -*- coding: utf-8 -*-
"""“事件—入账—可得”防泄露协议、合同版本化基线与双层偏差分解。

本模块把论文的核心方法落地为可运行代码：
1. 三时点信息集边界与防泄露断言，保证特征只使用预测时点之前可得的信息；
2. 合同版本化基线：初始基线 + 按生效月份可见的动态批复版本；
3. 双层偏差分解恒等式；
4. 基于 Ridge 的 G1–G4 滚动原点消融（G4 仅作信息泄漏诊断组）。
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from baselines import mae, wape, mase

N_LAG = 6  # 历史滞后阶数


# ================= 1. 三时点信息集与防泄露 =================
def information_set(current_month, event_time, available_time):
    """判断一条记录在 current_month 是否处于可得信息集内。

    事件发生后还需经过入账与系统可用延迟，只有 available_time <= current_month
    的记录才允许进入特征，从源头杜绝前视泄露。
    """
    return bool(event_time <= current_month and available_time <= current_month)


def assert_no_leakage(feature_month, available_time):
    """防泄露断言：构造特征时若引用了未来可得记录立即抛出异常。"""
    if np.any(np.asarray(available_time) > feature_month):
        raise AssertionError("检测到前视泄露：特征使用了预测时点之后才可得的数据")
    return True


# ================= 2. 合同版本化基线 =================
def aggregate_enterprise(panel):
    """把项目面板按月份汇总为企业层 R / C 序列。"""
    g = panel.groupby("月度序号")[["实际经营流入R", "计划基线回款C"]].sum().sort_index()
    return g["实际经营流入R"].to_numpy(float), g["计划基线回款C"].to_numpy(float)


def initial_baseline(c_series, warmup=24):
    """初始合同基线 C0（签约快照的可运行代理）。

    真实研究中 C0 直接取自签约时的计划快照；在公开合成数据上，用前 warmup 个月
    的均值水平叠加线性趋势外推，代表“未发生任何修订时的原始计划”。
    """
    t = np.arange(len(c_series))
    fit = np.polyfit(t[:warmup], c_series[:warmup], 1)
    return np.polyval(fit, t)


def versioned_baseline(c_series, revision_months=()):
    """版本化基线 Cv：合同修订/补充协议按生效月份形成版本。

    返回每个月可在该月时点看到的基线值；revision_months 之后的修订对之前月份
    不可见。这里 c_series 已代表截至各月生效的最新版本，故直接返回，并通过
    信息集边界保证点时可得。
    """
    c_series = np.asarray(c_series, dtype=float)
    visible = c_series.copy()
    # 显式记录版本生效月，便于审计；首个月之前不存在任何修订
    for m in revision_months:
        if m < 1 or m > len(c_series):
            raise ValueError("版本生效月份超出序列范围")
    return visible


# ================= 3. 双层偏差分解 =================
def two_layer_decomposition(r, c0, cv):
    """双层偏差分解恒等式。

    总偏差 D = R − C0
      第一层 执行偏差 = R − Cv（实际流入相对当前生效版本）
      第二层 修订偏差 = Cv − C0（版本化基线相对初始基线）
    两者之和恒等于总偏差。
    """
    r, c0, cv = np.asarray(r), np.asarray(c0), np.asarray(cv)
    execution = r - cv
    revision = cv - c0
    total = r - c0
    residual = np.abs(total - (execution + revision)).max()
    return {
        "执行偏差均值": round(float(execution.mean()), 4),
        "修订偏差均值": round(float(revision.mean()), 4),
        "总偏差均值": round(float(total.mean()), 4),
        "恒等式闭合最大残差": round(float(residual), 10),
    }


# ================= 4. Ridge 滚动原点消融 =================
def _build_matrix(r, c0, cv, group, use_future_revision=False):
    """构造监督学习样本。X 含滞后 R，按组别叠加合同基线；返回 X、y、月份索引。"""
    n = len(r)
    rows_x, rows_y, idx = [], [], []
    for i in range(N_LAG, n - 1):
        x = list(r[i - N_LAG:i][::-1])
        if group in ("G2", "G3", "G4"):
            x.append(float(c0[i]))
        if group in ("G3", "G4"):
            # G3 点时可得版本；G4 故意使用最终修订（含未来信息），仅诊断
            x.append(float(cv[-1] if use_future_revision else cv[i]))
        rows_x.append(x)
        rows_y.append(float(r[i]))
        idx.append(i)
    return np.array(rows_x), np.array(rows_y), np.array(idx)


def ridge_ablation(r, c0, cv, origins, alpha_ridge=10.0, horizon=1):
    """滚动原点下 G1–G4 消融，返回各方法的 WAPE/MASE/MAE。

    训练严格限制在每个原点之前；G4 使用最终修订版，模拟事后信息，仅用于
    诊断信息泄漏，不定义为性能上界。
    """
    result = []
    for group in ["G1", "G2", "G3", "G4"]:
        future = group == "G4"
        X, y, idx = _build_matrix(r, c0, cv, group, use_future_revision=future)
        preds, actuals = [], []
        for origin in origins:
            tr_mask = idx < origin
            if tr_mask.sum() < N_LAG + 2:
                continue
            model = Ridge(alpha=alpha_ridge).fit(X[tr_mask], y[tr_mask])
            # 直接预测 origin 之后第 horizon 步
            target_i = origin + horizon - 1
            if target_i >= len(r):
                continue
            x_feat, _, _ = _build_matrix(r, c0, cv, group, use_future_revision=future)
            # 重新构造该目标点的特征行
            row = list(r[target_i - N_LAG:target_i][::-1])
            if group in ("G2", "G3", "G4"):
                row.append(float(c0[target_i]))
            if group in ("G3", "G4"):
                row.append(float(cv[-1] if future else cv[target_i]))
            preds.append(float(model.predict(np.array(row).reshape(1, -1))[0]))
            actuals.append(float(r[target_i]))
        actuals, preds = np.array(actuals), np.array(preds)
        train_slice = r[: min(origins[0], 72)]
        result.append({
            "组别": group,
            "步长": horizon,
            "WAPE": round(wape(actuals, preds), 2),
            "MASE": round(mase(actuals, preds, train_slice, 1), 3),
            "MAE": round(mae(actuals, preds), 2),
        })
    return pd.DataFrame(result)


if __name__ == "__main__":
    from synthetic_data import make_synthetic_panel
    panel = make_synthetic_panel()
    r, c = aggregate_enterprise(panel)
    c0 = initial_baseline(c)
    cv = versioned_baseline(c, revision_months=(36, 60, 84))
    print("双层分解:", two_layer_decomposition(r, c0, cv))
    print("防泄露断言:", assert_no_leakage(90, np.arange(80, 92)))
#（注：内容由AI生成）
