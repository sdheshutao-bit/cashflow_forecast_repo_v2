# cashflow_forecast_repo_v2

施工企业分层现金流预测的可复现代码库，配套两篇学术论文（同一研究计划的两个互补问题）：

1. **《分层现金流一致性调和与保形区间校准研究》**：共享双隐层 MLP 基础预测、
   加总矩阵投影一致性调和（BU/OLS/WLS/MinT-Shrink）、滚动原点评估、
   DM/HAC/Harvey 检验、保形区间校准、零截断与跨主体复现；
2. **《施工企业现金流防泄露与双层分解研究》**：“事件—入账—可得”点时（PIT）
   防泄露协议、合同版本化基线、范围/执行双层偏差分解、Ridge 滚动原点消融、
   受控前视注入对照与发布时滞审计。

核心算法可在公开合成数据上运行；真实企业面板受保密协议限制不随仓库发布，
面向授权数据的审计脚本以路径占位符提供。

- GitHub 仓库：https://github.com/sdheshutao-bit/cashflow_forecast_repo_v2
- Zenodo 概念 DOI（始终指向最新版本）：[10.5281/zenodo.25635946](https://doi.org/10.5281/zenodo.25635946)
- 已核实固定归档：v1.0 [10.5281/zenodo.25635947](https://doi.org/10.5281/zenodo.25635947)、v1.1.0 [10.5281/zenodo.25680761](https://doi.org/10.5281/zenodo.25680761)
- 当前开发版本：**v1.3.0**（统计加固、跨主体复现、严格 PIT 与稳健性网格；Zenodo 固定版本 DOI：[10.5281/zenodo.25829817](https://doi.org/10.5281/zenodo.25829817)）
- 许可证：MIT

## 版本历史

| 版本 | 内容 | Zenodo 归档 |
|---|---|---|
| v1.0（2026-12-25） | 防泄露协议、合同版本化基线、双层分解、基准与保形模块 | [10.5281/zenodo.25635947](https://doi.org/10.5281/zenodo.25635947) |
| v1.1.0（2026-12-27） | 新增加总矩阵与 BU/OLS/WLS/MinT 投影调和、共享 MLP 基础预测器、零截断区间及测试，补充 CITATION.cff | [10.5281/zenodo.25680761](https://doi.org/10.5281/zenodo.25680761) |
| v1.2.0（2026-12-31） | 新增 r10–r15 重建实证、多模型对照、机制重算与 P2 单点基准审计脚本及聚合结果（`experiments/`、`results/`） | 见概念 DOI |
| v1.3.0（2026-12-31） | 新增 `experiments/statistical_hardening/`：多重校正/TOST/块自助/MCS、λ 与保形敏感性、泄露剂量、四家主体跨企业复现、严格发布日 PIT 与固定视野锚点、异常月/α/LOCF 稳健网格、发布计数核查；路径占位化与发布脱敏 | [10.5281/zenodo.25829817](https://doi.org/10.5281/zenodo.25829817) |

## 目录结构

```
cashflow_forecast_repo_v2/
├── README.md                 # 本说明
├── LICENSE                   # MIT 许可证
├── CITATION.cff              # 标准引用元数据（含 DOI）
├── requirements.txt          # 依赖清单
├── .gitignore                # 排除真实数据、压缩包与缓存
├── run_experiments.py        # 合成数据端到端示例
├── config/
│   └── rolling_origin.py     # 切分、滚动原点、模型参数集中配置
├── src/
│   ├── synthetic_data.py     # 合成序列与 60×108 合成面板（替代真实数据）
│   ├── data_validation.py    # SHA-256 快照校验与会计恒等式勾稽
│   ├── baselines.py          # 朴素/季节朴素/均值基准、MAE/WAPE/MASE、DM 检验
│   ├── conformal.py          # 分裂/分块保形区间与滚动原点评估
│   ├── contract_prior.py     # 防泄露协议、合同版本化基线、双层分解、Ridge 消融
│   ├── hierarchy.py          # 加总矩阵 S_R、BU/OLS/WLS/MinT 投影调和、零截断区间
│   └── mlp_model.py          # 180 维滞后特征（60 项目×3 特征）、共享 64–32 MLP
├── tests/                    # 单元测试（19 项）
├── experiments/
│   ├── r10_rebuild/ … r15_baseline_audit/   # r10–r15 重建与基准审计（v1.2.0）
│   └── statistical_hardening/               # r19–r28 统计加固与跨主体/PIT/稳健性
├── results/                  # r10–r15 聚合指标 JSON（无项目级明细）
└── CHANGELOG.md
```

## 环境要求与快速开始

- Python 3.9+；核心依赖 numpy、pandas、scipy、scikit-learn、openpyxl；
  补充实验使用 statsmodels、xgboost、lightgbm（PyTorch 可选），见 `requirements.txt`。

```bash
pip install -r requirements.txt
python run_experiments.py     # 合成数据端到端示例
python -m pytest -q           # 单元测试
```

## 模块与论文内容对应

| 论文内容 | 对应模块/批次 |
|---|---|
| 层级加总矩阵、跨层级失配、BU/OLS/WLS/MinT 调和、λ 敏感性 | `src/hierarchy.py`、`statistical_hardening/work_r19` |
| 调和后保形、零截断、滚动/加权/非对称分位变体与校准 PIT | `src/hierarchy.py`、`src/conformal.py`、`work_r19`、`work_r23` |
| 180 维滞后特征、共享 MLP、多种子集成 | `src/mlp_model.py` |
| 三时点 PIT 协议、合同版本化基线、双层偏差分解、G1–G4 | `src/contract_prior.py`、`work_r19`、`work_r22`、`work_r23` |
| 朴素/季节朴素/均值基准、MASE、DM（HAC+Harvey） | `src/baselines.py`、`work_r19` |
| BH/Holm、TOST、时间块自助、MCS | `statistical_hardening/work_r19` |
| 四家主体跨企业复现、时滞审计、发布计数 | `work_r21`、`work_r28_pubcounts` |
| 异常月留一、Ridge α、LOCF 上限等稳健性 | `work_r25` |

## 评估口径（避免误读）

- 随机种子 `SEED=2026`（个别早期阳性对照另用种子 42，以脚本为准）。
- 论文二主评估为 **8 个稀疏滚动原点** `[60,66,72,78,84,90,96,102]`（每 6 个月一次），
  不是逐月滚动；小样本下 DM、自助区间与等价检验按推断不确定性解释。
- `R_t` 为**现金到账月（入账时间戳）**；申请—批复间隔很短，批复—到账主要是正常账期，
  不得将正常账期误判为数据泄露。
- G4 等注入未来信息的结果是**受控前视反事实/虚高上限**，不是上线可达精度。
- 跨主体部分为四家委托方提供并认定的结构同构脱敏主体，企业层独立单位 N=4，
  项目—月为嵌套观测，不能写作“21600 个独立样本”。
- λ=0.3 为事前惯例设定，未用于选参。

## 数据说明

- 仓库**不含任何真实企业面板、合同/回款台账或时间戳 Excel/CSV**；`.gitignore`
  排除 `*.xlsx/*.xls`、`data/real/`、`data/private/` 与压缩包。
- `src/synthetic_data.py` 生成结构一致的合成面板用于无数据自测，合成数值不代表论文结论。
- 授权数据复现：`statistical_hardening/` 等面向真实面板的脚本以 `${CASHFLOW_ROOT}`
  占位符表示数据根；运行前替换为本地授权数据路径，或在加载处改为读取
  `os.environ["CASHFLOW_ROOT"]`。代码内 `ENT-001~004`、`PRJ-xxx` 为不可逆匿名主键，
  与聚合 JSON 键和结果文件名一致；论文统一称 A–D 主体，映射表不随仓库发布。
- 聚合 JSON 仅含指标、区间与检验统计量；如个别合作主体授权范围受限，
  以期刊补充材料或受控获取方式提供，公开范围以授权为准。

## 代码可用性声明（论文用，发版后回填固定 DOI）

> 复现代码、合成数据脚本、单元测试与聚合结果托管于
> GitHub（https://github.com/sdheshutao-bit/cashflow_forecast_repo_v2），
> 并在 Zenodo 归档（v1.3.0 固定版本 DOI：10.5281/zenodo.25829817；概念 DOI：10.5281/zenodo.25635946），采用 MIT 许可证。
> 原始企业面板与时间戳受保密协议限制不公开；论文数值对应聚合结果与
> `experiments/statistical_hardening/` 脚本，表号—脚本—JSON 对应见 `docs/supplement_map.csv`。

## 许可证与引用

MIT License，详见 `LICENSE`。引用请使用 `CITATION.cff` 与对应固定版本 DOI：

> 和树涛, 许学斌. cashflow_forecast_repo_v2 (v1.3.0)[CP/OL]. Zenodo, 2026.
> DOI: 10.5281/zenodo.25829817. https://doi.org/10.5281/zenodo.25829817
> 概念 DOI: 10.5281/zenodo.25635946.

历史版本：v1.0 DOI [10.5281/zenodo.25635947](https://doi.org/10.5281/zenodo.25635947)；
v1.1.0 DOI [10.5281/zenodo.25680761](https://doi.org/10.5281/zenodo.25680761)。
