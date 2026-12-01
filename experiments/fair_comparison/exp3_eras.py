"""Experiment 3: branding share of attribution by release era (5-fold cross-fitted model).
Writes results/exp3_eras.json.
"""
from common import *
from sklearn.model_selection import KFold
fr = build().reset_index(drop=True)
def no_brand(c): return [x for x in c if not (group_of(x)[0]=='extrinsic' and x!='log_budget') and group_of(x)[0]!='post_release']
kf = KFold(5, shuffle=True, random_state=42)
oof = {'comb': np.zeros(len(fr)), 'nob': np.zeros(len(fr))}; G = {k: np.zeros(len(fr)) for k in ['Budget','Branding','Intrinsic']}
for a, b in kf.split(fr):
    o = fit_eval(fr.iloc[a], fr.iloc[b], sets=['combined'], extra_sets={'nob': no_brand})
    idx = fr.iloc[b].sort_values(['release_date','id']).index.values  # fit_eval sorts test
    oof['comb'][idx] = o['pred']['combined'][0]; oof['nob'][idx] = o['pred']['nob'][0]
    cols = o['cols']['combined']; v, _ = tree_shap(o['models']['combined'][0]['model'], o['xte'][cols])
    for k, m in {'Budget':[c=='log_budget' for c in cols], 'Branding':[group_of(c)[0]=='extrinsic' and c!='log_budget' for c in cols], 'Intrinsic':[group_of(c)[0]=='intrinsic' for c in cols]}.items():
        G[k][idx] = v[:, np.array(m)].sum(1)
y = np.log(fr.revenue_real.values); yr = fr.release_year.values
eras = [('pre-1980',0,1979),('1980s',1980,1989),('1990s',1990,1999),('2000s',2000,2009),('2010-16',2010,2016)]
rng = np.random.default_rng(0); res = {}
def share(ix): a = {k: np.abs(G[k][ix]).mean() for k in G}; s = sum(a.values()); return {k: a[k]/s for k in a}
def dbr(ix): return r2_score(y[ix], oof['comb'][ix]) - r2_score(y[ix], oof['nob'][ix])
boots = {}
for name, s, e in eras:
    ix = np.where((yr>=s)&(yr<=e))[0]; bs = []; bd = []
    for _ in range(1000):
        j = rng.choice(ix, len(ix)); bs.append(share(j)['Branding']); bd.append(dbr(j))
    boots[name] = (np.array(bs), np.array(bd))
    res[name] = {'n': int(len(ix)), 'oof_R2': r(r2_score(y[ix], oof['comb'][ix])), 'group_shap_share': {k: r(v) for k,v in share(ix).items()},
                 'branding_share_ci': [r(x) for x in np.percentile(bs,[2.5,97.5])], 'dR2_from_branding': r(dbr(ix)), 'dR2_ci': [r(x) for x in np.percentile(bd,[2.5,97.5])]}
    print(name, res[name], flush=True)
d = boots['2010-16'][0] - boots['1980s'][0]
res['branding_share_2010s_minus_1980s'] = {'diff': r(res['2010-16']['group_shap_share']['Branding'] - res['1980s']['group_shap_share']['Branding']), 'ci': [r(x) for x in np.percentile(d,[2.5,97.5])]}
print(res['branding_share_2010s_minus_1980s'])
json.dump(res, open(RESULTS / 'exp3_eras.json', 'w'), indent=1)
