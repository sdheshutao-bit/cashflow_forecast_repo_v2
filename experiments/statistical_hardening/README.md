# 统计加固与跨主体复现实验（r19–r28）

本目录收录两篇论文在统计加固、跨经营主体复现、发布日点时（PIT）协议、
稳健性网格与发布计数核查阶段的**计算脚本与聚合结果 JSON**。
论文正文/在线补充材料中的对应表格，由这些聚合结果与既有 `results/`（r10–r15）共同支撑；
表号—脚本—结果文件的逐表血缘见随版本提供的 `docs/supplement_map.csv`。

> 范围说明：Word 排版、字数压缩、表格拆分、DOI 回填、审稿回应等文档构建脚本
> 不属于统计复现代码，未纳入本目录（仅在作者内部归档保留）。

## 批次索引

| 批次 | 主要脚本 | 聚合结果 | 内容与关键口径 |
|---|---|---|---|
| r19 | `r19_infer.py` | `inference_results.json` | DM 检验（HAC 长期方差、Harvey 小样本修正）、BH/Holm 多重校正、时间块自助、TOST 等价检验（0.5/1/2 pp）、模型置信集（MCS） |
| r19 | `r19_lambda_conformal.py` | `lambda_levels.json`、`conformal_rolling.json` | λ 敏感性（λ=0.3 为事前设定而非选参）、滚动/指数加权/非对称分位保形变体与覆盖率—宽度—截断对比 |
| r19 | `r19_dose_mask.py` | `dose_mask_results.json` | 前视信息注入剂量—响应与掩码对照（受控反事实，非可达精度） |
| r21 | `r21_cross_firm_p1.py`、`r21_cross_firm_p2.py`、`r21_cross_firm_group.py`、`r21_cross_firm_stats.py` | `cross_firm_p1.json`、`cross_firm_p2.json`、`cross_firm_group.json`、`cross_firm_stats.json`、`timestamp_audit.json` | 四家结构同构脱敏主体（代码内 `ENT-001~004`，论文称 A–D）的分层 WAPE、调和失配、保形、G1/G3/G4 与时滞统计。企业层独立单位 N=4，项目—月为嵌套观测，非 21600 个独立样本 |
| r22 | `r22_pit_walkforward.py`、`r22_pit_fixedh.py`、`r22_aging_check.py` | `pit_walkforward_all.json`、`pit_walkforward_ENT-001.json`、`pit_fixedh_ENT-001.json`、`aging_check.json` | 按发布时间戳的严格点时过滤、LOCF 可得性编码、固定预测视野 h 与信息老化检查。`R_t` 为现金到账月（入账时间戳）；申请—批复约 5 天、批复—到账主要为正常账期，不得记为泄露 |
| r23 | `r23_leadtime_anchor.py`、`r23_p1_conformal_pit.py`、`r23_pub_delay_dose.py` | `leadtime_anchor.json`、`p1_conformal_pit.json` | 固定共同目标月与提前量锚点协议（分离“信息提前”与“预测视野”）；论文一保形校准池的发布日过滤；发布延迟剂量探索 |
| r25 | `r25_robust_grid.py`、`r25b_alpha_locf_all.py` | `r25_robust.json`、`r25_alpha_locf.json` | 推断网格、异常峰值月留一与中位 APE 稳健性、Ridge α 网格、LOCF 最大填充月数敏感性 |
| r28 | `c8_pub_counts.py` | `c8_pub_counts.json` | 发布比例与标签剔除行数/分母的可重跑计数核查（四家×评估原点） |

`gen_report*.py` 为读取同目录 JSON 生成汇总文本的辅助脚本，不产生新的统计量。

## 统一评估设定

- 随机种子：`SEED=2026`（部分早期阳性对照另用种子 42，以对应脚本为准）。
- 论文二主评估为 **8 个稀疏滚动原点** `[60, 66, 72, 78, 84, 90, 96, 102]`，
  间隔 6 个月，并非逐月滚动；原点数有限，配对检验与自助区间应按小样本解释。
- Ridge 基线：标准化特征、`α=1.0`、非负截断；论文一 λ=0.3 为事前惯例设定。
- 所有 WAPE/MAE 等均为聚合指标；JSON 不含逐项目合同、逐笔回款或时间戳明细。

## 数据路径配置

发布版脚本中的作者本机绝对路径已统一替换为占位符 `${CASHFLOW_ROOT}`
（个别早期脚本为 `${HOME}`）。由于原始企业面板受保密协议限制不随仓库分发，
这些脚本面向“获授权数据 + 内部运行环境”的审计复现：

1. 将 `${CASHFLOW_ROOT}` 替换为本地数据根目录，或在各脚本加载处改为
   `os.environ["CASHFLOW_ROOT"]`；
2. 按 `docs/data_dictionary.md`（如提供）放置 A/B/C/D 面板与时间戳文件；
3. 无真实数据时，可运行仓库根目录 `run_experiments.py` 与 `pytest`，
   在合成面板上验证核心算法流程（合成结果不代表论文真实数值）。

代码内 `ENT-001~004`、`PRJ-xxx` 为不可逆匿名主键，与 JSON 键、结果文件名一致；
论文正文统一表述为 A–D 主体。主体—代号映射表属内部资料，不随公开仓库发布。
