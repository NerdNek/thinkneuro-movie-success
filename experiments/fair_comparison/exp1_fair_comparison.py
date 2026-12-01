"""Experiment 1: the six-feature-set fair comparison shown on the poster.

Feature-set names: budget_only = budget only; branding_only = branding only;
intrinsic = content only; extrinsic = budget + branding;
combined_minus_branding = budget + content; combined = all three.
Also: paired-bootstrap tests, group-level SHAP shares, and shuffled-target checks.
Writes results/exp1.json (and results/test_preds.npy, not committed).
"""
from common import *
fr = build(); tr, te, cut = time_split(fr)
print('n', len(fr), len(tr), len(te), cut.date())
def no_brand(c): return [x for x in c if not (group_of(x)[0]=='extrinsic' and group_of(x)[1]!='Budget') and group_of(x)[0]!='post_release']
def no_budget(c): return [x for x in c if x!='log_budget' and group_of(x)[0]!='post_release']
def brand_only(c): return [x for x in c if group_of(x)[0]=='extrinsic' and group_of(x)[1]!='Budget']
def intr_budget(c): return no_brand(c)
o = fit_eval(tr, te, extra_sets={'combined_minus_branding': no_brand, 'combined_minus_budget': no_budget, 'branding_only': brand_only})
sc = scores(o); print({k: (r(a), r(b)) for k, (a, b) in sc.items()})
res = {'base': {k: (r(a), r(b)) for k, (a, b) in sc.items()}}
pairs = [('combined','extrinsic'),('extrinsic','intrinsic'),('combined','intrinsic'),('extrinsic','budget_only'),('combined','budget_only'),('intrinsic','budget_only'),
         ('combined','combined_minus_branding'),('combined','combined_minus_budget'),('branding_only','intrinsic'),
         ('extrinsic','combined_minus_branding')]
res['paired'] = {}
for a,b in pairs:
    pb = paired_boot(o,a,b); res['paired'][f'{a} - {b}'] = {k:(r(v) if not isinstance(v,list) else [r(x) for x in v]) for k,v in pb.items()}
    print(a,'-',b,res['paired'][f'{a} - {b}'])
# grouped SHAP
cols = o['cols']['combined']; vals, ev = tree_shap(o['models']['combined'][0]['model'], o['xte'][cols])
masks = {'Budget': np.array([c=='log_budget' for c in cols]),
         'Branding': np.array([group_of(c)[0]=='extrinsic' and c!='log_budget' for c in cols]),
         'Intrinsic': np.array([group_of(c)[0]=='intrinsic' for c in cols])}
print('n features per group', {k:int(m.sum()) for k,m in masks.items()})
soa = {k: np.abs(vals[:,m]).mean(0).sum() for k,m in masks.items()}; t=sum(soa.values())
aos = {k: np.abs(vals[:,m].sum(1)).mean() for k,m in masks.items()}; t2=sum(aos.values())
res['shap_sum_of_abs'] = {k:r(v/t) for k,v in soa.items()}; res['shap_abs_of_groupsum'] = {k:r(v/t2) for k,v in aos.items()}
print(res['shap_sum_of_abs'], res['shap_abs_of_groupsum'])
# bootstrap CI for group shap shares (abs of group sum)
rng=np.random.default_rng(1); G={k:vals[:,m].sum(1) for k,m in masks.items()}; draws=[]
for _ in range(1000):
    i=rng.integers(0,len(vals),len(vals)); a={k:np.abs(v[i]).mean() for k,v in G.items()}; s=sum(a.values()); draws.append([a[k]/s for k in G])
res['shap_abs_of_groupsum_ci'] = {k:[r(x) for x in np.percentile(np.array(draws)[:,j],[2.5,97.5])] for j,k in enumerate(G)}
print(res['shap_abs_of_groupsum_ci'])
# shuffle target sanity
os_ = fit_eval(tr, te, sets=['extrinsic','intrinsic','combined'], shuffle=True)
res['shuffled_target'] = {k:(r(a),r(b)) for k,(a,b) in scores(os_).items()}; print('shuffle', res['shuffled_target'])
# shuffle test labels relative to preds (permutation null for combined)
rng=np.random.default_rng(3); y=o['yte']; p=o['pred']['combined'][0]; nulls=[r2_score(rng.permutation(y),p) for _ in range(1000)]
res['perm_null_combined_R2_max']=r(max(nulls)); print('perm null max',max(nulls))
json.dump(res, open(RESULTS / 'exp1.json', 'w'), indent=1)
np.save(RESULTS / 'test_preds.npy', {k:v for k,v in o['pred'].items()}, allow_pickle=True)
