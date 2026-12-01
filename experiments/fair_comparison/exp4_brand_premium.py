"""Experiment 4: branding premium and the fixed-budget packaging-vs-story what-if grid.
Writes results/exp4_brand.json.
"""
from common import *
from src.features import branding_columns
from src.scenarios import make_film, career_at_percentile
fr = build(); tr, te, _ = time_split(fr); res = {}
for seed in [42, 0, 1, 7]:
    o = fit_eval(tr, te, sets=['combined'], seed=seed)
    cols = o['cols']['combined']; reg = o['models']['combined'][0]; X = o['xte'][cols]
    obs = np.exp(M.predict_model(reg, X, 'reg'))
    off = X.copy(); br = branding_columns(cols); off[br] = 0.0
    gap = obs - np.exp(M.predict_model(reg, off, 'reg'))
    med = X.copy(); m = o['xtr'][cols][br].median(); 
    for c in br: med[c] = m[c]
    gap_med = obs - np.exp(M.predict_model(reg, med, 'reg'))
    rng = np.random.default_rng(0); bm = [gap[rng.integers(0,len(gap),len(gap))].mean() for _ in range(2000)]
    res[f'seed{seed}'] = {'mean_gap_M': r(gap.mean()/1e6), 'mean_ci_M': [r(x/1e6) for x in np.percentile(bm,[2.5,97.5])], 'median_gap_M': r(np.median(gap)/1e6),
        'share_pos': r((gap>0).mean()), 'pct_of_pred_median': r(np.median(gap/obs)), 'vs_typical_branding_mean_M': r(gap_med.mean()/1e6), 'vs_typical_median_M': r(np.median(gap_med)/1e6),
        'top10pct_share_of_total_gap': r(np.sort(gap)[::-1][:len(gap)//10].sum()/gap.sum())}
    print(seed, res[f'seed{seed}'], flush=True)
    if seed == 42:
        b = o_builder = FeatureBuilder().fit(tr.sort_values(['release_date','id']).reset_index(drop=True))
        horror = dict(genres=["Horror"], overview="After a funeral, two estranged siblings return to their isolated family home and realize something violent is waiting in the dark.", keywords=["horror","haunted house","siblings","isolation"], runtime=94, month=10)
        tent = dict(genres=["Action","Adventure","Science Fiction"], overview="A team of heroes reunites to stop an ancient warlord from destroying the city, racing from a space battle to a final showdown.", keywords=["superhero","team","space","battle","city"], runtime=136, month=6)
        nopack = dict(studio="Independent", franchise=False, cast=career_at_percentile(b,'cast',0), director=career_at_percentile(b,'director',0))
        pack = dict(studio="Disney", franchise=True, cast=career_at_percentile(b,'cast',95), director=career_at_percentile(b,'director',90))
        grid = {}
        for budget in [2e6, 40e6, 180e6]:
            for cn, cc in [('horror_content', horror), ('tentpole_content', tent)]:
                for pn, pp in [('no_packaging', nopack), ('star_packaging', pack)]:
                    f = make_film(budget=budget, language='en', **cc, **pp); x = b.transform(f)[cols]
                    grid[f'${int(budget/1e6)}M|{cn}|{pn}'] = r(np.exp(M.predict_model(reg, x, 'reg'))[0]/1e6)
        res['grid_predicted_revenue_M'] = grid; print(grid)
        res['train_budget_pctiles_M'] = [r(x/1e6) for x in np.percentile(tr.budget_real, [5,50,95,99])]
json.dump(res, open(RESULTS / 'exp4_brand.json', 'w'), indent=1)
