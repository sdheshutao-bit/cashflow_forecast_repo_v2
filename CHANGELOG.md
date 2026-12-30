# 更新日志

## v1.2.0（2026-12-31）

审稿期补充实验与可复现性整理：

- 新增 `experiments/`：按 r10–r15 轮次归档滚动调和、防泄露、多预测器对照、
  机制重算与基准口径审计脚本；
- 新增 `results/`：归档各轮聚合指标 JSON（不含项目级明细与真实 Excel）；
- 新增 `experiments/r15_baseline_audit/recompute_p2_naive_direct.py`，
  将论文二朴素/季节基准统一为 8 原点、第 h 目标月单点与标准 12 月同比，
  输出与 `results/r15/p2_naive_direct.json` 一致；
- 补充 `experiments/README.md`，说明数据配置、r15 口径纠正与小样本统计边界；
- 依赖补充 XGBoost、LightGBM、statsmodels 与可选 PyTorch（深度学习对照）。

Word 排版、字数压缩、期刊适配与投稿回应脚本不属于研究复现代码，未纳入本版本。

## v1.1.0（2026-12-27）

- 新增加总矩阵与 BU/OLS/WLS/MinT-Shrink 投影调和；
- 共享 MLP 基础预测器、零截断保形区间；
- 补充 CITATION.cff 与层级/MLP 单元测试。
- Zenodo 版本 DOI：10.5281/zenodo.25680761。

## v1.0（2026-12-25）

- 防泄露“事件—入账—可得”协议、合同版本化基线、双层偏差分解；
- 基准、保形与数据校验模块。
- Zenodo 版本 DOI：10.5281/zenodo.25635947。
