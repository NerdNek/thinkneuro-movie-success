"""Experiment 2: robustness checks. Usage: python exp2_robustness.py {seeds|splits|filters|cv}
Writes results/exp2_<mode>.json.
"""
from common import *
import sys
from sklearn.model_selection import KFold
mode = sys.argv[1]; res = {}
def row(o):
    s = scores(o); pc = paired_boot(o,'combined','extrinsic',n=1000); pe = paired_boot(o,'extrinsic','intrinsic',n=1000)
    return {'scores': {k:(r(a),r(b)) for k,(a,b) in s.items()}, 'comb-ext dR2 ci': [r(x) for x in pc['dR2_ci']], 'ext-int dR2 ci': [r(x) for x in pe['dR2_ci']], 'n_test': int(len(o['yte']))}
if mode == 'seeds':
    fr = build(); tr, te, _ = time_split(fr)
    for s in [0, 1, 7, 123, 2024]:
        o = fit_eval(tr, te, seed=s); res[f'seed{s}'] = {k:(r(a),r(b)) for k,(a,b) in scores(o).items()}; print(s, res[f'seed{s}'], flush=True)
elif mode == 'splits':
    fr = build()
    for cut in ['2009-01-01', '2010-01-01', '2013-01-01', '2014-01-01']:
        tr, te = split_at(fr, cut); o = fit_eval(tr, te); res[cut] = row(o); print(cut, len(tr), res[cut], flush=True)
elif mode == 'filters':
    for mm in [1e5, 1e6]:
        fr = build(mm); tr, te, cut = time_split(fr); o = fit_eval(tr, te)
        res[f'min{int(mm)}'] = row(o); res[f'min{int(mm)}']['n'] = int(len(fr)); res[f'min{int(mm)}']['cutoff']=str(cut.date()); print(mm, len(fr), res[f'min{int(mm)}'], flush=True)
    # also drop extreme ROI (>100x or <1%) as suspected unit errors
    fr = build(); m = (fr.revenue/fr.budget).between(0.01, 100); fr2 = fr[m]
    tr, te, cut = time_split(fr2); o = fit_eval(tr, te); res['roi_0.01_100'] = row(o); res['roi_0.01_100']['n']=int(len(fr2)); print('roi', len(fr2), res['roi_0.01_100'], flush=True)
elif mode == 'cv':
    # random 5-fold CV (non-temporal; career priors still strictly earlier)
    fr = build().reset_index(drop=True); kf = KFold(5, shuffle=True, random_state=42); acc = {s: [] for s in SETS}
    for i, (a, b) in enumerate(kf.split(fr)):
        o = fit_eval(fr.iloc[a], fr.iloc[b])
        for k,(x,y) in scores(o).items(): acc[k].append((x,y))
        print('fold', i, {k:(r(x),r(y)) for k,(x,y) in scores(o).items()}, flush=True)
    res = {k: {'R2_mean': r(np.mean([v[0] for v in vs])), 'R2_sd': r(np.std([v[0] for v in vs], ddof=1)), 'AUC_mean': r(np.mean([v[1] for v in vs])), 'AUC_sd': r(np.std([v[1] for v in vs], ddof=1))} for k, vs in acc.items()}
    print(res)
json.dump(res, open(RESULTS / f'exp2_{mode}.json', 'w'), indent=1)
