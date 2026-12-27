# cashflow_forecast_repo_v2

施工企业三级分层现金流预测的可复现代码库，同时配套两篇学术论文：

1. **《分层现金流预测的一致性调和方法研究》**：共享双隐层 MLP 基础预测、
   加总矩阵投影一致性调和（BU/OLS/WLS/MinT-Shrink）、保形区间校准与零截断；
2. **《施工企业现金流防泄露协议研究》**：“事件—入账—可得”三时点防泄露协议、
   合同版本化基线、双层偏差分解与 Ridge 滚动原点消融。

全部核心实验均可在公开合成数据上一键复现；真实企业脱敏数据因合规要求不随仓库发布。

- GitHub 仓库：https://github.com/sdheshutao-bit/cashflow_forecast_repo_v2
- Zenodo 概念 DOI（始终指向最新版本）：[10.5281/zenodo.25635946](https://doi.org/10.5281/zenodo.25635946)
- 最新版本 v1.1.0 归档 DOI：[10.5281/zenodo.25680761](https://doi.org/10.5281/zenodo.25680761)
- 许可证：MIT

## 版本历史

| 版本 | 内容 | Zenodo 归档 |
|---|---|---|
| v1.0（2026-12-25） | 防泄露协议、合同版本化基线、双层分解、基准与保形模块 | [10.5281/zenodo.25635947](https://doi.org/10.5281/zenodo.25635947) |
| v1.1.0（2026-12-27） | 新增加总矩阵与 BU/OLS/WLS/MinT 投影调和、共享 MLP 基础预测器、零截断区间及对应测试，补充 CITATION.cff | [10.5281/zenodo.25680761](https://doi.org/10.5281/zenodo.25680761) |

## 目录结构

```
cashflow_forecast_repo_v2/
├── README.md                 # 本说明
├── LICENSE                  # MIT 许可证
├── CITATION.cff             # 标准引用元数据（含 DOI）
├── requirements.txt         # 依赖清单
├── .gitignore               # 排除真实数据与缓存
├── run_experiments.py       # 一键复现全部实验
├── config/
│   └── rolling_origin.py    # 切分、滚动原点、模型参数集中配置
├── src/
│   ├── synthetic_data.py    # 合成序列与 60×108 合成面板（替代真实数据）
│   ├── data_validation.py   # SHA-256 快照校验与会计恒等式勾稽
│   ├── baselines.py         # 朴素/季节朴素/均值基准、MAE/WAPE/MASE、DM 检验
│   ├── conformal.py         # 分裂/分块保形区间与滚动原点评估
│   ├── contract_prior.py    # 防泄露协议、合同版本化基线、双层分解、Ridge 消融
│   ├── hierarchy.py         # 加总矩阵 S_R、BU/OLS/WLS/MinT 投影调和、零截断区间
│   └── mlp_model.py         # 180 维滞后特征、共享 64–32 MLP 与多种子集成
└── tests/
    ├── test_basics.py       # 基础单元测试
    ├── test_hierarchy.py    # 层级矩阵与调和测试
    └── test_mlp.py          # 特征构造与 MLP 集成测试
```

## 环境要求

- Python 3.9 及以上；
- 依赖：numpy、pandas、scipy、scikit-learn、openpyxl（见 `requirements.txt`）。

安装：

```bash
pip install -r requirements.txt
```

## 快速开始

一键运行全部实验（无需真实数据，自动生成合成面板）：

```bash
python run_experiments.py
```

运行单元测试（需安装 pytest：`pip install pytest`）：

```bash
python -m pytest
```

## 模块与论文内容对应

| 论文内容 | 对应模块 |
|---|---|
| 层级加总矩阵 S_R、跨层级失配度量 | `src/hierarchy.py` |
| BU/OLS/WLS/MinT-Shrink 投影调和、λ 敏感性 | `src/hierarchy.py` |
| 调和后保形区间与零截断 | `src/hierarchy.py` |
| 180 维滞后特征、共享 64–32 MLP、5 种子集成 | `src/mlp_model.py` |
| 三时点防泄露协议、信息集边界 | `src/contract_prior.py` |
| 合同版本化基线、双层偏差分解 | `src/contract_prior.py` |
| G1–G4 滚动原点消融 | `src/contract_prior.py` |
| 朴素基准、MASE、DM 显著性检验 | `src/baselines.py` |
| 分裂/分块保形、滚动原点 | `src/conformal.py` |
| 数据快照哈希、勾稽核验 | `src/data_validation.py` |

## 数据说明

- 公开仓库**不含真实企业数据**，`.gitignore` 已排除所有 `.xlsx/.xls` 及私有目录；
- `src/synthetic_data.py` 用固定随机种子生成结构一致的 60 项目 × 108 个月
  （6,480 行）合成面板，保证实验流程可被读者独立复现；
- 对接真实数据时，可在内部环境按 `data_validation` 的字段口径读取 Excel，
  并复用 `baselines`、`conformal`、`contract_prior` 的全部函数，切分参数以
  `config/rolling_origin.py` 为准。

## 代码可用性声明（论文用）

> 本文代码与复现流程托管于 GitHub：https://github.com/sdheshutao-bit/cashflow_forecast_repo_v2
> （最新版本 v1.1.0，归档 DOI：https://doi.org/10.5281/zenodo.25680761；
> 概念 DOI：https://doi.org/10.5281/zenodo.25635946）。仓库包含全部源代码、
> 单元测试、依赖清单与合成数据生成脚本；因涉及企业脱敏数据，原始数据集不公开，
> 读者可通过合成数据复现全部实验流程。

## 许可证

本项目基于 MIT 许可证发布，详见 `LICENSE`。

## 引用

如本仓库对您的研究有帮助，请按 `CITATION.cff` 或归档 DOI 引用，并注明版本号：

> 和树涛, 许学斌. cashflow_forecast_repo_v2 (v1.1.0)[CP/OL]. Zenodo, 2026.
> DOI: 10.5281/zenodo.25680761. https://doi.org/10.5281/zenodo.25680761

历史版本 v1.0：DOI 10.5281/zenodo.25635947。
