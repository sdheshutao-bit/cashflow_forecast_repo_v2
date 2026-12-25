# -*- coding: utf-8 -*-
"""滚动原点回测的集中配置。

论文与代码统一从这里读取切分参数，避免在多个脚本里硬编码。
真实数据共 108 个月（月度序号 1–108），前 6 个月用于回溯长度 L=6。
"""

# ---- 数据切分（与论文一致）----
N_MONTHS = 108            # 总月数
LOOKBACK = 6               # 输入回溯长度 L
TRAIN_END = 78             # 训练区间结束月（M7–M78，共 72 个月）
CAL_END = 90               # 校准区间结束月（M79–M90，共 12 个月）
# 测试区间 M91–M108，共 18 个月

# ---- 滚动原点 ----
MIN_TRAIN_WINDOW = 60      # 最小训练窗
ORIGIN_STEP = 6            # 原点前移步长
ORIGINS = [60, 66, 72, 78, 84, 90, 96, 102]
HORIZON = 6                # 每原点向后预测月数

# ---- 模型与检验参数 ----
RIDGE_ALPHA = 10.0         # Ridge L2 正则系数（固定设定）
TARGET_COVERAGE = 0.90     # 保形目标覆盖率
ALPHA = 1 - TARGET_COVERAGE
SEASONAL_PERIOD = 12       # 月度年度周期
BLOCK_LENGTH = 3           # 分块保形块长
DM_HORIZON = 3             # DM 检验 HAC 截断步长
RANDOM_SEED = 42
#（注：内容由AI生成）
