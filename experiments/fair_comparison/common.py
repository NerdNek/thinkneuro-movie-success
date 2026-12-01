"""Shared helpers for the fair-comparison experiments.

Reuses the project's own cleaning, feature, and model code from src/ (read-only),
so every experiment uses the same leakage-safe features and LightGBM settings
as the main pipeline.
"""
import sys, json, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
RESULTS = HERE / 'results'
RESULTS.mkdir(exist_ok=True)

import numpy as np, pandas as pd
from sklearn.metrics import r2_score, roc_auc_score
import src.modeling as M, src.features as F, src.config as C, src.cleaning as CL
from src.cleaning import load_movies_and_credits
from src.features import compute_career_features, compute_franchise_features, time_split, FeatureBuilder, columns_for, group_of
from src.explain import tree_shap

RAW = ROOT / 'data' / 'raw'
SETS = ['budget_only', 'extrinsic', 'intrinsic', 'combined']

def build(min_money=1000.0):
    CL.MIN_NOMINAL_BUDGET = min_money; CL.MIN_NOMINAL_REVENUE = min_money
    fr, _ = load_movies_and_credits(RAW / 'tmdb_5000_movies.csv', RAW / 'tmdb_5000_credits.csv')
    fr = compute_franchise_features(compute_career_features(fr))
    return fr

def split_at(frame, cutoff):
    fr = frame.sort_values(['release_date', 'id']).reset_index(drop=True)
    c = pd.Timestamp(cutoff)
    return fr[fr.release_date < c].copy(), fr[fr.release_date >= c].copy()

def set_seed(s):
    M.SEED = s; F.SEED = s

def fit_eval(train, test, sets=SETS, extra_sets=None, shuffle=False, seed=42):
    set_seed(seed)
    train = train.sort_values(['release_date', 'id']).reset_index(drop=True)
    test = test.sort_values(['release_date', 'id']).reset_index(drop=True)
    b = FeatureBuilder().fit(train)
    xtr = b.transform(train); xte = b.transform(test)
    ytr = np.log(train.revenue_real.values); yte = np.log(test.revenue_real.values)
    ctr = train.is_hit.values; cte = test.is_hit.values
    if shuffle:
        rng = np.random.default_rng(seed); p = rng.permutation(len(ytr)); ytr = ytr[p]; ctr = ctr[p]
    allc = list(xtr.columns)
    colsets = {s: columns_for(s, allc) for s in sets}
    if extra_sets: colsets.update({k: v(allc) for k, v in extra_sets.items()})
    out = {'yte': yte, 'cte': cte, 'pred': {}, 'models': {}, 'xte': xte, 'xtr': xtr, 'cols': colsets}
    for s, cols in colsets.items():
        r = M.fit_model(xtr[cols], ytr, 'reg', 'lightgbm'); pr = M.predict_model(r, xte[cols], 'reg')
        k = M.fit_model(xtr[cols], ctr, 'clf', 'lightgbm'); pk = M.predict_model(k, xte[cols], 'clf')
        out['pred'][s] = (pr, pk); out['models'][s] = (r, k)
    return out

def scores(o):
    return {s: (r2_score(o['yte'], p[0]), roc_auc_score(o['cte'], p[1])) for s, p in o['pred'].items()}

def paired_boot(o, a, b, n=2000, seed=0):
    rng = np.random.default_rng(seed); y, c = o['yte'], o['cte']; N = len(y)
    pa, pb = o['pred'][a], o['pred'][b]
    dr, da = [], []
    for _ in range(n):
        i = rng.integers(0, N, N)
        dr.append(r2_score(y[i], pa[0][i]) - r2_score(y[i], pb[0][i]))
        da.append(roc_auc_score(c[i], pa[1][i]) - roc_auc_score(c[i], pb[1][i]))
    dr, da = np.array(dr), np.array(da)
    obs_r = r2_score(y, pa[0]) - r2_score(y, pb[0]); obs_a = roc_auc_score(c, pa[1]) - roc_auc_score(c, pb[1])
    p = lambda d: float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
    return {'dR2': obs_r, 'dR2_ci': list(np.percentile(dr, [2.5, 97.5])), 'p_R2': p(dr),
            'dAUC': obs_a, 'dAUC_ci': list(np.percentile(da, [2.5, 97.5])), 'p_AUC': p(da)}

def r(x): return round(float(x), 3)
