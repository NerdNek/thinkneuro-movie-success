# Fair-comparison experiments

These scripts produce the numbers and the bar chart on the poster. Each feature group (branding, content) is tested both without budget and on top of budget, giving six feature sets:

| Name in code | Poster label |
|---|---|
| `budget_only` | Budget only |
| `branding_only` | Branding only |
| `intrinsic` | Content only |
| `extrinsic` | Budget + branding |
| `combined_minus_branding` | Budget + content |
| `combined` | Combined |

All scripts reuse `src/` (same cleaning, leakage-safe features, LightGBM settings, and time split) through `common.py`.

| Script | What it does | Output |
|---|---|---|
| `exp1_fair_comparison.py` | Six feature sets on the time-split test (642 films): R², hit AUC, paired-bootstrap tests (2,000 resamples), group-level SHAP shares | `results/exp1.json` |
| `exp2_robustness.py` | Seeds, split dates, data filters, random 5-fold CV (original four sets) | `results/exp2_*.json` |
| `exp3_eras.py` | Branding share of attribution by release era (5-fold cross-fitted model) | `results/exp3_eras.json` |
| `exp4_brand_premium.py` | Median branding premium and the fixed-budget packaging vs story grid | `results/exp4_brand.json` |
| `poster_figures.py` | Six-bar chart from `results/exp1.json` | `figures/figB_fair_comparison.png` |

## Run

From the repository root, with the TMDB CSVs in `data/raw/` (`make download`):

```bash
cd experiments/fair_comparison
python exp1_fair_comparison.py        # ~1–2 minutes
python exp2_robustness.py seeds       # also: splits, filters, cv
python exp3_eras.py
python exp4_brand_premium.py
python poster_figures.py
```

Key poster numbers in `results/exp1.json`:
- R² (`base`, first value): budget 0.424, branding 0.342, content 0.294, budget + branding 0.474, budget + content 0.478, combined 0.508.
- `paired`:
  - `branding_only - intrinsic` p = 0.183.
  - `extrinsic - combined_minus_branding` R² p = 0.838, AUC p = 0.012.
  - `combined - extrinsic` +0.034 [−0.007, 0.084], p = 0.118.
