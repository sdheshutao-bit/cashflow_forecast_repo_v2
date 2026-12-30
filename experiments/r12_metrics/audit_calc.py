# -*- coding: utf-8 -*-
import re
print('========== 文档内算术复算 ==========')
def pct(a,b): return 100*a/b

# P1 低值坍缩
actual=53445.64; pred=14781.28
print(f'[P1] 14781.28/53445.64 = {pred/actual*100:.2f}%  (论文称“低27.66%”)')
print(f'     (actual-pred)/actual = {(actual-pred)/actual*100:.2f}%  (真正“低了”的幅度)')
print(f'     校准均值46879.48: pred/calib={pred/46879.48*100:.2f}%')
# 均值比
print(f'[P1] 测试/校准 均值比 = {53445.64/46879.48:.4f} (论文1.14)')
# 区间
lb=-53004.33; w=135650.40; w2=82646.07
print(f'[P1] 宽度降幅 = {(w-w2)/w*100:.2f}% (论文39.07)')
print(f'     平均上界=下界+宽度 = {lb+w:.2f} 与零截断宽度 {w2:.2f} 差 {lb+w-w2:.2f}')
print(f'     宽度/月均流入: 对称 {w/actual:.3f}(论文2.54), 截断 {w2/actual:.3f}(论文1.55)')
print(f'[P1] 77.8% 对应 18 个月: 0.778*18={0.778*18:.2f} -> 14/18={14/18*100:.2f}%')
# 表3 WAPE 极差
ent=[72.69,72.67,72.65,72.63,72.61]
print(f'[P1] 五法企业WAPE极差={max(ent)-min(ent):.2f}pp; 四调和(除Base)极差={72.67-72.61:.2f}pp (论文“0.06”)')

# P2 MAE差
print(f'[P2] h1 MAE差 29168.85-3339.65={29168.85-3339.65:.2f} (论文25829.20)')
print(f'     h3 MAE差 10342.32-1487.96={10342.32-1487.96:.2f} (论文8854.36)')
w=[0.365,0.355,0.280]; g=[-0.98,-0.47,0.63]
print(f'[P2] 权重和={sum(w):.3f}; 加权群增益={sum(a*b for a,b in zip(w,g)):.3f}pp (论文-0.35)')
print(f'[P2] 表2企业汇总 G3-G1 h1 = {49.17-48.86:.2f}pp (G1=48.86,G3=49.17); 正文4.3用48.98/49.33差={49.33-48.98:.2f}')

print()
print('========== real_data.xlsx 独立复算 ==========')
try:
    import pandas as pd
    xl='./work_review/real_data.xlsx'
    x3=pd.read_excel(xl,sheet_name='3_企业层月度汇总(108个月)')
    x2=pd.read_excel(xl,sheet_name='2_60个项目台账与合同参数')
    x4=pd.read_excel(xl,sheet_name='4_项目级月度明细面板(6480行)')
    def col(df,key):
        return [c for c in df.columns if key in str(c)][0]
    m=col(x3,'月度序号'); R=col(x3,'实际经营流入'); C=col(x3,'计划基线回款'); D=col(x3,'回款偏差')
    x3=x3.sort_values(m)
    test=x3[x3[m]>=91]; cal=x3[(x3[m]>=79)&(x3[m]<=90)]
    print(f'企业表行数={len(x3)}; 测试n={len(test)} 校准n={len(cal)}')
    print(f'测试 R 均值={test[R].mean():.2f} (论文53445.64), std(ddof=1)={test[R].std(ddof=1):.2f} (论文24569.57), std(ddof=0)={test[R].std(ddof=0):.2f}')
    print(f'校准 R 均值={cal[R].mean():.2f} (论文46879.48); 比值={test[R].mean()/cal[R].mean():.4f}')
    print(f'D=R-C 最大误差={ (x3[D]-(x3[R]-x3[C])).abs().max():.4f}')
    cc=col(x3,'合同金额')
    print(f'企业合同金额: 唯一值数={x3[cc].nunique()}, 值={x3[cc].unique()[:3]} (论文3280732.29万元/328.07亿)')
    # 60项目合同合计
    c2=col(x2,'合同金额')
    print(f'60项目台账合同合计={x2[c2].sum():.2f}万元; 项目数={len(x2)}')
    # 分群
    g4=col(x4,'所属项目群'); r4=col(x4,'实际经营流入'); m4=col(x4,'月度序号')
    print('明细行数=',len(x4),' 群=',x4[g4].value_counts().to_dict())
    for label,sub in [('全108月',x4),('测试M91-108',x4[x4[m4]>=91]),('校准M79-90',x4[(x4[m4]>=79)&(x4[m4]<=90)])]:
        s=sub.groupby(g4)[r4].sum(); tot=s.sum()
        print(f'  流入权重({label}): '+' '.join(f'{k}={v/tot:.3f}' for k,v in s.items()))
    # 跨层加总：项目R合计 vs 企业R
    print(f'项目明细R合计={x4[r4].sum():.2f}; 企业表R合计={x3[R].sum():.2f}; 差={x4[r4].sum()-x3[R].sum():.2f}')
    # 项目合同是否各月恒定
    c4=col(x4,'合同金额'); p4=col(x4,'项目编号')
    nun=x4.groupby(p4)[c4].nunique()
    print(f'每项目合同金额随月变化的项目数={(nun>1).sum()} (0=各月恒定)')
except Exception as e:
    import traceback; traceback.print_exc()
