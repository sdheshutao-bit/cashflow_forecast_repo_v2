# -*- coding: utf-8 -*-
"""第十三轮 P2 机制指标口径修正。
用户已拍板：60 项目 x 108 月 = 6480 行全部为真实脱敏数据；旧表中
“30 真实项目/模拟扩展/含真实项目数 0,30”为历史误标。
因此“近期子样本”改为【时间窗】定义：第 73—108 月（共 36 个月）、
全部 60 个项目，按项目聚合（每项目 36 月），截面 n=60。
全样本仍为 60 项目 x 108 月。只读取数值，不修改原始 Excel。
"""
import json
import numpy as np
import pandas as pd
from scipy import stats

BASE = '.'
DATA = BASE + '/work_r10/uploaded_1230.xlsx'
OUT = BASE + '/work_r13/p2_mechanism_r13.json'

s2 = pd.read_excel(DATA, sheet_name='2_60个项目台账与合同参数')
s4 = pd.read_excel(DATA, sheet_name='4_项目级月度明细面板(6480行)')
assert len(s4) == 6480 and s4['项目编号'].nunique() == 60
assert s4['月度序号'].min() == 1 and s4['月度序号'].max() == 108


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


def group_block(d, col):
    groups = []
    for key, g in d.groupby(col):
        if len(g) >= 2:
            groups.append((str(key), g['dev_D_over_C'].dropna(), len(g)))
    res = {}
    if len(groups) >= 2:
        if len(groups) == 2:
            u, p = stats.mannwhitneyu(groups[0][1], groups[1][1], alternative='two-sided')
            res['test'] = 'MannWhitney'
        else:
            h, p = stats.kruskal(*[g[1] for g in groups])
            res['test'] = 'KruskalWallis'
        res['p'] = round(float(p), 4)
    res['groups'] = {name: {'n': n, '偏差率中位数': round(float(v.median()), 4)}
                     for name, v, n in groups}
    return res


full = agg_panel(s4).merge(s2, on='项目编号', how='left')
late = s4[s4['月度序号'] >= 73]
assert late['月度序号'].nunique() == 36 and late['项目编号'].nunique() == 60
recent = agg_panel(late).merge(s2, on='项目编号', how='left')

result = {
    '口径说明': '全样本=60项目x108月；近期=第73-108月共36月、全部60项目（按项目36月聚合）。',
    'contract_total_wanyuan': round(float(s2['合同金额_万元'].sum()), 2),
    'full_60x108': corr_block(full, '全60项目x108月'),
    'recent_60x36': corr_block(recent, '近期第73-108月，60项目x36月'),
    'groups_full': {
        '规模三分位': group_block(full.assign(规模组=pd.qcut(full['合同金额_万元'], 3, labels=['小', '中', '大'])), '规模组'),
        '项目类型': group_block(full, '项目类型'),
        '所属项目群': group_block(full, '所属项目群'),
        '约定支付滞后期': group_block(full, '合同约定支付滞后期_月'),
    },
    'groups_recent': {
        '规模三分位': group_block(recent.assign(规模组=pd.qcut(recent['合同金额_万元'], 3, labels=['小', '中', '大'])), '规模组'),
        '项目类型': group_block(recent, '项目类型'),
        '所属项目群': group_block(recent, '所属项目群'),
        '约定支付滞后期': group_block(recent, '合同约定支付滞后期_月'),
    },
}

with open(OUT, 'w', encoding='utf-8') as f:
    json.dump(result, f, ensure_ascii=False, indent=2)
print(json.dumps(result, ensure_ascii=False, indent=2))
