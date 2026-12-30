# -*- coding: utf-8 -*-
"""第十轮 P2 增补实验（高效缓存版）。
复用 rebuild_a_data 点时特征；数据=主目录 real_data.xlsx。
块：1 多模型G1-G4(8原点) 2 加密滚动原点(Ridge) 3 时滞 4 分群bootstrap 5 受控泄露。
所有注入均为人为未来信息的受控对照，不代表真实单据事件。结果增量写入 json。
"""
import sys, json, math, warnings
import numpy as np
import pandas as pd
from scipy import stats
warnings.filterwarnings('ignore')

BASE = '.'
sys.path.insert(0, BASE + '/work_final/reproduce_p2/recovered_src')
import rebuild_a_data as AD  # noqa
AD.REAL = BASE + '/work_review/real_data.xlsx'
OUT = BASE + '/work_r10'
ORIG8 = [60, 66, 72, 78, 84, 90, 96, 102]
SEED, BOOT_SEED = 42, 2026

df, X = AD.load_panel()
AD.group_cols(X)
MONTHS = df['月度序号'].values; PROJ = df['项目编号'].values
TGT = df['_target'].values; C = df['_C'].values
GROUPS = df['所属项目群'].values
Xv = X.values; COL = {c: i for i, c in enumerate(X.columns)}
GRP_NAMES = sorted(df['所属项目群'].unique())

R = {}  # 预测缓存


def align(v, m, p, h):
    lk = pd.DataFrame({'m': m, 'p': p, 'v': v}).set_index(['p', 'm'])['v']
    keys = list(zip(p, m + h))
    return np.nan_to_num(np.array([lk.get(k, np.nan) for k in keys]), nan=0.0)


def make_model(name):
    from sklearn.linear_model import Ridge, Lasso
    from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
    if name == 'Ridge':
        return Ridge(alpha=1.0)
    if name == 'Lasso':
        return Lasso(alpha=0.05, max_iter=20000, random_state=SEED)
    if name == 'RF':
        return RandomForestRegressor(n_estimators=200, min_samples_leaf=2,
                                      n_jobs=2, random_state=SEED)
    if name == 'HistGB':
        return HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05,
                                             random_state=SEED)
    if name == 'LGB':
        import lightgbm as lgb
        return lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, verbose=-1,
                                 random_state=SEED, n_jobs=2)
    raise ValueError(name)


def run_one(model_name, gname, h, info_cut, extra=None, leak_scaler=False):
    from sklearn.preprocessing import StandardScaler
    y_al = align(TGT, MONTHS, PROJ, h)
    cidx = [COL[c] for c in AD.GROUPS[gname]]
    tr = MONTHS <= info_cut - h
    pm = MONTHS == info_cut

    def ec(mask):
        if extra is None:
            return None
        kind = extra[0]
        if kind == 'C_future':
            return align(C, MONTHS, PROJ, h)[mask]
        if kind == 'R_future':
            return align(TGT, MONTHS, PROJ, h)[mask]
        if kind == 'C_mean':
            k = extra[1]
            cs = sum(align(C, MONTHS, PROJ, hh) for hh in range(h, h + k)) / k
            return cs[mask]
        raise ValueError(kind)

    Xtr = Xv[tr][:, cidx]; Xp = Xv[pm][:, cidx]
    if extra is not None:
        Xtr = np.column_stack([Xtr, ec(tr)]); Xp = np.column_stack([Xp, ec(pm)])
    if leak_scaler:
        base_all = Xv[:, cidx]
        if extra is not None:
            base_all = np.column_stack([base_all, ec(np.ones(len(Xv), bool))])
        sc = StandardScaler().fit(base_all)
    else:
        sc = StandardScaler().fit(Xtr)
    mdl = make_model(model_name)
    mdl.fit(sc.transform(Xtr), y_al[tr])
    pred = np.maximum(mdl.predict(sc.transform(Xp)), 0)
    pids = PROJ[pm]
    tm = MONTHS == info_cut + h
    amap = dict(zip(PROJ[tm], TGT[tm]))
    actual = np.array([amap.get(p, 0.0) for p in pids])
    return pids, pred, actual, GROUPS[pm]


def ent(model, g, h, origins, extra=None, leak_scaler=False, cache=True):
    key = (model, g, h, tuple(origins), str(extra), leak_scaler)
    if cache and key in R:
        return R[key]
    P, A = [], []
    for o in origins:
        _, pp, aa, _ = run_one(model, g, h, o, extra, leak_scaler)
        P.append(pp.sum()); A.append(aa.sum())
    out = (np.array(P), np.array(A))
    if cache:
        R[key] = out
    return out


def wape(a, p):
    return float(np.abs(a - p).sum() / np.abs(a).sum() * 100)


def mae(a, p):
    return float(np.abs(a - p).mean())


def dm(e1, e2, h):
    n = len(e1)
    d = np.abs(e1) - np.abs(e2)
    db = d.mean()
    if h <= 1:
        vd = np.var(d, ddof=1)
    else:
        gs = [np.mean((d - db) ** 2)]
        for k in range(1, h):
            gs.append(np.mean((d[k:] - db) * (d[:-k] - db)))
        vd = gs[0] + 2 * sum(gs[1:])
        if not np.isfinite(vd) or vd <= 0:
            vd = np.var(d, ddof=1)
    st = db / math.sqrt(max(vd, 1e-12) / n)
    corr = (n + 1 - 2 * h + h * (h - 1) / n) / n
    st *= math.sqrt(max(corr, 1e-12))
    p = 2 * stats.t.sf(abs(st), df=n - 1)
    return [round(float(st), 3), round(float(p), 4)]


res = {'meta': {'orig8': ORIG8, 'h': [1, 3], 'seed': SEED, 'boot_seed': BOOT_SEED,
                'note': '8原点为主；加密原点评估月份不同，不替换主表；注入为受控未来信息对照'},
       'models': {}, 'dense': {}, 'lag': {}, 'groups': {}, 'leakage': {}}


def save():
    with open(OUT + '/p2_pred_results.json', 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=2)


# 1. 多模型
print('===1 多模型===', flush=True)
for mn in ['Ridge', 'Lasso', 'RF', 'HistGB', 'LGB']:
    res['models'][mn] = {}
    for h in [1, 3]:
        arrs = {}
        for g in ['G1', 'G2', 'G3', 'G4']:
            ex = ('C_future',) if g == 'G4' else None
            P, A = ent(mn, g, h, ORIG8, extra=ex)
            arrs[g] = (P, A)
            res['models'][mn]['%s_h%d' % (g, h)] = {'wape': round(wape(A, P), 2),
                                                    'mae': round(mae(A, P), 2)}
        A = arrs['G1'][1]
        res['models'][mn]['DM_h%d' % h] = {
            'G3-G1': dm(A - arrs['G1'][0], A - arrs['G3'][0], h),
            'G4-G3': dm(A - arrs['G3'][0], A - arrs['G4'][0], h)}
    print(mn, json.dumps({k: v for k, v in res['models'][mn].items()
                          if k.startswith('G')}, ensure_ascii=False), flush=True)
    save()

# 2. 加密原点 Ridge
print('===2 加密原点===', flush=True)
for label, og in [('quarter15', list(range(60, 103, 3))),
                  ('monthly43', list(range(60, 103)))]:
    res['dense'][label] = {'n': len(og)}
    for h in [1, 3]:
        ar = {}
        for g, ex in [('G1', None), ('G3', None), ('G4', ('C_future',))]:
            P, A = ent('Ridge', g, h, og, extra=ex, cache=False)
            ar[g] = (P, A)
        A = ar['G1'][1]
        res['dense'][label]['h%d' % h] = {
            g: {'wape': round(wape(A, ar[g][0]), 2), 'mae': round(mae(A, ar[g][0]), 2)}
            for g in ['G1', 'G3', 'G4']}
        res['dense'][label]['h%d' % h]['DM_G3_G1'] = dm(A - ar['G1'][0], A - ar['G3'][0], h)
        res['dense'][label]['h%d' % h]['DM_G4_G3'] = dm(A - ar['G3'][0], A - ar['G4'][0], h)
    print(label, res['dense'][label], flush=True)
    save()

# 3. 时滞
print('===3 时滞===', flush=True)
for h in [1, 3]:
    res['lag']['h%d' % h] = {}
    for s in [0, 1, 2, 3]:
        P, A = [], []
        for o in ORIG8:
            target = o + h
            info = target - (h + s)
            _, pp, aa, _ = run_one('Ridge', 'G3', h + s, info)
            P.append(pp.sum()); A.append(aa.sum())
        P, A = np.array(P), np.array(A)
        res['lag']['h%d' % h]['s%d' % s] = {'wape': round(wape(A, P), 2),
                                           'mae': round(mae(A, P), 2)}
    print('h%d' % h, res['lag']['h%d' % h], flush=True)
save()

# 4. 分群
print('===4 分群===', flush=True)
gd = {gn: {k: [] for k in ['a1', 'p1', 'a3', 'p3']} for gn in GRP_NAMES}
for o in ORIG8:
    for g, pk, ak in [('G1', 'p1', 'a1'), ('G3', 'p3', 'a3')]:
        _, pp, aa, gg = run_one('Ridge', g, 1, o)
        for gn in GRP_NAMES:
            m = gg == gn
            gd[gn][pk].append(pp[m].sum()); gd[gn][ak].append(aa[m].sum())
for gn in GRP_NAMES:
    for k in gd[gn]:
        gd[gn][k] = np.array(gd[gn][k])
den = sum(np.abs(gd[gn]['a1']).sum() for gn in GRP_NAMES)
weights = {gn: float(np.abs(gd[gn]['a1']).sum() / den) for gn in GRP_NAMES}
rng = np.random.default_rng(BOOT_SEED)
boot = {gn: [] for gn in GRP_NAMES}; overall = []
for _ in range(2000):
    idx = rng.integers(0, 8, 8)
    n1 = n3 = dd = 0.0
    for gn in GRP_NAMES:
        d = gd[gn]
        a1, p1, a3, p3 = d['a1'][idx], d['p1'][idx], d['a3'][idx], d['p3'][idx]
        boot[gn].append(wape(a1, p1) - wape(a3, p3))
        n1 += np.abs(a1 - p1).sum(); n3 += np.abs(a3 - p3).sum(); dd += np.abs(a1).sum()
    overall.append((n1 - n3) / dd * 100)
kw_samples = []
for gn in GRP_NAMES:
    d = gd[gn]
    ci = np.percentile(boot[gn], [2.5, 97.5])
    res['groups'][gn] = {'weight': round(weights[gn], 4),
                         'G1': round(wape(d['a1'], d['p1']), 2),
                         'G3': round(wape(d['a3'], d['p3']), 2),
                         'drop_point': round(wape(d['a1'], d['p1']) - wape(d['a3'], d['p3']), 2),
                         'boot_mean': round(float(np.mean(boot[gn])), 2),
                         'ci95': [round(float(ci[0]), 2), round(float(ci[1]), 2)]}
    kw_samples.append(np.abs(d['a3'] - d['p3']) / (np.abs(d['a3']) + 1e-12) * 100)
Hkw, pkw = stats.kruskal(*kw_samples)
cia = np.percentile(overall, [2.5, 97.5])
res['groups']['_overall'] = {'boot_mean': round(float(np.mean(overall)), 2),
                            'ci95': [round(float(cia[0]), 2), round(float(cia[1]), 2)],
                            'kw_H': round(float(Hkw), 3), 'kw_p': round(float(pkw), 4)}
print(json.dumps(res['groups'], ensure_ascii=False), flush=True)
save()

# 5. 泄露场景
print('===5 泄露注入===', flush=True)
specs = [('G3_clean', 'G3', None, False),
         ('G4_future_contract', 'G3', ('C_future',), False),
         ('L_future_realized_R', 'G3', ('R_future',), False),
         ('L_future_C_mean3', 'G3', ('C_mean', 3), False),
         ('L_fullsample_scaler', 'G3', None, True)]
for h in [1, 3]:
    res['leakage']['h%d' % h] = {}
    for name, g, ex, ls in specs:
        P, A = ent('Ridge', g, h, ORIG8, extra=ex, leak_scaler=ls, cache=False)
        res['leakage']['h%d' % h][name] = {'wape': round(wape(A, P), 2),
                                          'mae': round(mae(A, P), 2)}
    print('h%d' % h, res['leakage']['h%d' % h], flush=True)
save()
print('ALL DONE', flush=True)
