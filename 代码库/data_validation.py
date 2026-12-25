# -*- coding: utf-8 -*-
"""数据快照校验与会计恒等式勾稽。

- SHA-256 哈希用于固定数据快照，保证实验可追溯、可复现；
- 勾稽核验检查项目层汇总与企业层是否一致，以及内部恒等式是否满足容差。
"""

import hashlib
import numpy as np
import pandas as pd

# 工程容差（万元），与论文一致
TOLERANCE = 0.05


def sha256_bytes(data):
    """对字节串计算 SHA-256 十六进制摘要。"""
    return hashlib.sha256(data).hexdigest()


def sha256_file(file_path, chunk_size=1 << 20):
    """对文件分块计算 SHA-256（适合较大的数据快照）。"""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_dataframe(df):
    """对 DataFrame 内容计算确定性哈希。

    先按列名排序、重置索引，再对每行哈希，结果与行的物理顺序无关地
    依赖于内容；同一数据重复计算得到相同摘要。
    """
    ordered = df.reindex(sorted(df.columns), axis=1).sort_values(
        by=sorted(df.columns)).reset_index(drop=True)
    row_hashes = pd.util.hash_pandas_object(ordered, index=False)
    return hashlib.sha256(row_hashes.to_numpy().tobytes()).hexdigest()


def check_reconciliation(panel, enterprise, value_col="实际经营流入R"):
    """勾稽：项目面板按月汇总 vs 企业层序列，返回最大绝对差异。"""
    agg = panel.groupby("月度序号")[value_col].sum().sort_index().to_numpy(float)
    n = min(len(agg), len(enterprise))
    diff = np.abs(agg[:n] - np.asarray(enterprise, dtype=float)[:n])
    return float(diff.max())


def check_internal_identity(panel):
    """内部恒等式：回款偏差 D = 实际流入 R − 计划基线 C。"""
    calc = panel["实际经营流入R"] - panel["计划基线回款C"]
    return float(np.abs(calc - panel["回款偏差D"]).max())


def run_validation(panel, enterprise):
    """执行全部勾稽核验并返回结构化报告（含是否通过）。"""
    recon_err = check_reconciliation(panel, enterprise)
    identity_err = check_internal_identity(panel)
    report = {
        "面板快照SHA256": sha256_dataframe(panel),
        "加总勾稽最大误差": round(recon_err, 6),
        "内部恒等式最大误差": round(identity_err, 6),
        "容差阈值": TOLERANCE,
        "加总勾稽通过": bool(recon_err <= TOLERANCE),
        "内部恒等式通过": bool(identity_err <= TOLERANCE),
    }
    report["整体通过"] = bool(report["加总勾稽通过"] and report["内部恒等式通过"])
    return report


if __name__ == "__main__":
    from synthetic_data import make_synthetic_panel, enterprise_series
    p = make_synthetic_panel()
    y = enterprise_series(p)
    import json
    print(json.dumps(run_validation(p, y), ensure_ascii=False, indent=2))
#（注：内容由AI生成）
