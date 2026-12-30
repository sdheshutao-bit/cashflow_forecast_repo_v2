# -*- coding: utf-8 -*-
"""第十轮 P2 合同/回款机制的描述性分析（不做因果声称）。
字段边界（重要）：
- 有：合同存量额、项目类型/群、预付/进度/质保比例、合同约定支付滞后期(条款值1-2月)、
      月度计划基线C/实际流入R/偏差D、真实-模拟标识。
- 无：合同变更签证次数与审批时间戳、实际审批/入账/到账时间、逐笔单据。
因此“变更频率”只能用计划基线C的时序调整幅度作代理；“审批时滞”只能分析合同约定
付款滞后期这一条款变量；结论限定为相关与分组差异，不写成实际审批时滞的因果效应。
真实窗口：仅“是否真实数据=是”的行（30项目 x 36月）；全样本含5400行模拟扩展，单列。
"""
import json
import numpy as np
import pandas as pd
from scipy import stats

BASE = '.'
DATA = BASE + '/work_review/real_data.xlsx'
OUT = BASE + '/work_r10'

s2 = pd.read_excel(DATA, sheet_name='2_60个项目台账与合同参数')
s4 = pd.read_excel(DATA, sheet_name='4_项目级月度明细面板(6480行)')


def agg_panel(df):
    rows = []
    for pid, g in df.groupby('项目编号'):
        C = g['计划基线回款C_t_万元'].to_numpy(float)
        R = g['实际经营流入R_t_万元'].to_numpy(float)
        D = g['回款偏差D_t_万元'].to_numpy(float)
        cmean = C.mean()
        rows.append({
            '项目编号': pid,
            'n_months': len(g),
            'C_sum': C.sum(), 'R_sum': R.sum(), 'D_sum': D.sum(),
            'realize_R_over_C': R.sum() / C.sum() if abs(C.sum()) > 1e-9 else np.nan,
            'dev_D_over_C': D.sum() / C.sum() if abs(C.sum()) > 1e-9 else np.nan,
            'C_cv': C.std() / cmean if abs(cmean) > 1e-9 else np.nan,
            # 计划基线月度调整幅度（代理“基线变更/重排活跃度”，非签证次数）
            'C_adj_rate': np.abs(np.diff(C)).mean() / cmean if abs(cmean) > 1e-9 else np.nan,
        })
    return pd.DataFrame(rows)


def corr_block(d, label):
    out = {'label': label, 'n_projects': int(len(d))}
    pairs = [('合同金额_万元', 'R_sum', '合同额-累计回款'),
             ('合同金额_万元', 'realize_R_over_C', '合同额-基线回款实现率'),
             ('合同金额_万元', 'dev_D_over_C', '合同额-偏差率'),
             ('合同金额_万元', 'C_adj_rate', '合同额-计划调整幅度'),
             ('C_adj_rate', 'dev_D_over_C', '计划调整幅度-偏差率'),
             ('C_cv', 'dev_D_over_C', '计划波动-偏差率')]
    out['spearman'] = {}
    for x, y, name in pairs:
        sub = d[[x, y]].dropna()
        if len(sub) >= 8 and sub[x].std() > 0 and sub[y].std() > 0:
            rho, p = stats.spearmanr(sub[x], sub[y])
            out['spearman'][name] = {'rho': round(float(rho), 3),
                                      'p': round(float(p), 4), 'n': int(len(sub))}
    return out


def group_block(d, col, min_group=2):
    res = {}
    groups = []
    for key, g in d.groupby(col):
        if len(g) >= min_group:
            groups.append((str(key), g['dev_D_over_C'].dropna(),
                           g['realize_R_over_C'].dropna(), len(g)))
    if len(groups) >= 2:
        if len(groups) == 2:
            u, p = stats.mannwhitneyu(groups[0][1], groups[1][1], alternative='two-sided')
            test = 'MannWhitney'
        else:
            h, p = stats.kruskal(*[g[1] for g in groups])
            test = 'KruskalWallis'
        res['test'] = test
        res['p'] = round(float(p), 4)
    res['groups'] = {name: {'n': n,
                            '偏差率中位数': round(float(dev.median()), 4),
                            '回款实现率中位数': round(float(real.median()), 4)}
                     for name, dev, real, n in groups}
    return res


# 合并台账
full = agg_panel(s4).merge(s2, on='项目编号', how='left')
real_mask = s4['是否真实数据'].astype(str).str.startswith('是')
real_months = sorted(s4.loc[real_mask, '月度序号'].unique())
real_df = agg_panel(s4[real_mask]).merge(s2, on='项目编号', how='left')

result = {
    'contract_total_wanyuan': round(float(s2['合同金额_万元'].sum()), 2),
    'contract_total_note': '60个项目存量合同额合计，不可跨月累加',
    'real_window_months': [int(real_months[0]), int(real_months[-1]), len(real_months)],
    'full_sample': corr_block(full, '全60项目（含模拟扩展，仅作稳健性）'),
    'real_only': corr_block(real_df, '仅30真实项目x36月'),
    'groups_full': {
        '项目类型': group_block(full, '项目类型'),
        '所属项目群': group_block(full, '所属项目群'),
        '约定支付滞后期': group_block(full, '合同约定支付滞后期_月'),
    },
    'groups_real': {
        '项目类型': group_block(real_df, '项目类型'),
        '所属项目群': group_block(real_df, '所属项目群'),
        '约定支付滞后期': group_block(real_df, '合同约定支付滞后期_月'),
    },
}

# 合同规模三分位（全样本与真实）
for key, d in [('full', full), ('real', real_df)]:
    try:
        d = d.copy()
        d['规模组'] = pd.qcut(d['合同金额_万元'], 3, labels=['小', '中', '大'])
        result['size_tertile_' + key] = group_block(d, '规模组')
    except Exception as e:
        result['size_tertile_' + key] = {'error': str(e)}

with open(OUT + '/p2_mechanism.json', 'w', encoding='utf-8') as f:
    json.dump(result, f, ensure_ascii=False, indent=2)

print(json.dumps(result, ensure_ascii=False, indent=2))
print('\n已保存', OUT + '/p2_mechanism.json')
