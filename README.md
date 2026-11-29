# Evaluating studio branding with actor recognition vs intrinsic content to predict movie success

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NerdNek/thinkneuro-movie-success/blob/main/notebooks/ThinkNeuro_Movie_Success_Poster.ipynb)

Pre-release models of box office on the [TMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata). The question is how much of a prediction comes from extrinsic packaging — budget, star power, the director's track record, studio family, and franchise status — and how much comes from the film itself: genre, runtime, release timing, language, keywords, and plot text.

Star power and franchise flags use only films released on a strictly earlier date. Vote average, vote count, and popularity are left out of the main models. A separate, clearly labeled run puts them back so the leakage is visible.

## Colab notebook

`notebooks/ThinkNeuro_Movie_Success_Poster.ipynb` is a self-contained poster notebook: title through references, with the study code inlined so it runs in Colab without the rest of this repository. The first code cells install the pinned packages and load the two CSVs (Kaggle API or Colab secrets, an already mounted Drive folder, a file upload, local `data/raw/`, or the same public mirrors as `src/download.py`). Figures are written at 300 dpi under `figures/`. Set `SAVE_FIGURES_TO_DRIVE = True` in the last cell to copy them to Google Drive.

## Setup

Tested on CPython 3.12. The pinned packages publish macOS Apple Silicon wheels. On a Mac, if LightGBM fails to import, install OpenMP once with `brew install libomp` and retry. Python 3.13 and 3.14 should work when wheels for those interpreters are available; this environment was run on 3.12.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data

The canonical files are `tmdb_5000_movies.csv` and `tmdb_5000_credits.csv` from the Kaggle dataset above. They are gitignored.

`python -m src.download` (also the first step of `make all`) tries, in order:

1. Files already in `data/raw/`.
2. The Kaggle API, if `~/.kaggle/kaggle.json` or `KAGGLE_USERNAME` / `KAGGLE_KEY` is set (`pip install kaggle` for the client).
3. Pinned public mirrors of the same extract, so a machine without Kaggle credentials can still run.

To download by hand: save both CSVs into `data/raw/` and rerun.

Dollars in the models and figures are 2016 CPI-U. The index is vendored in `src/data/cpi_u_annual.json` (FRED `CPIAUCSL` annual means for 1947–2016, plus the historical BLS CPI-U annual averages for 1913–1946).

## Run

```bash
make all
```

That is `python -m src.run_all`. It cleans the extract, builds leakage-safe features, fits ridge / logistic baselines and LightGBM on budget-only, extrinsic, intrinsic, combined, and post-release feature sets, writes bootstrap intervals and time-series cross-validation, SHAP group shares, the brand-premium counterfactuals, the era walk-forward, the miss list, the two hypothetical films, and the poster figures.

```bash
make test    # leakage rules, no download required
make app     # streamlit run app/streamlit_app.py
```

`make test` does not need the CSVs. `make all` does.

Random seed is 42. LightGBM is fit on one thread with deterministic mode on.

## What the model is allowed to know

| Group | Features | Rule |
|---|---|---|
| Extrinsic | log real budget; top-3 billed actors' prior leading-role count and prior mean log revenue; director prior count, mean log revenue, and hit rate; studio family; franchise flag | Cast, director, and franchise statistics are computed from films with a strictly earlier release date. Same-day releases do not see each other. |
| Intrinsic | genres, runtime, release-month sine/cosine, summer and holiday indicators, original language, overview length, keyword SVD, plot SVD | TF–IDF and SVD are fit on the training rows of that fit only, including each cross-validation fold. |
| Excluded | `vote_average`, `vote_count`, `popularity` | Used only in the hatched post-release comparison. |

A hit is nominal revenue at least twice nominal budget. The regression target is the natural log of inflation-adjusted revenue. The test set is the latest fifth of films by release date; training is everything strictly earlier. Inside the training period, a five-fold expanding window retunes each model.

This Kaggle extract has no `belongs_to_collection` column. Franchise labels use sequel / prequel / reboot keywords and earlier titles in the modeling table. The first film in a series is not flagged.

## Outputs

| Path | What it is |
|---|---|
| `reports/results.md` | Sample, metrics, SHAP shares, counterfactuals, misses, and the poster Results and Conclusions drafts |
| `reports/metrics.json` | The same numbers, machine-readable |
| `reports/predictions_test.csv` | Test-set predictions and the two dollar gaps |
| `reports/figures/fig01_distribution.png` … `fig09_hypothetical.png` | 300 dpi poster figures |
| `reports/figures/figA_group_shap_share_corrected.png` … `figE_robustness.png` | Audit figures: group-level SHAP shares, paired-bootstrap model comparison, packaging vs content at a fixed $40M budget, branding share by era (cross-fitted), and robustness across seeds, split dates, and stricter money filters |
| `poster_outline.md` | Suggested landscape ePoster layout using those figures |
| `models/poster_model.joblib` | Combined models loaded by the Streamlit demo (gitignored; rebuilt by `make all`) |
| `notebooks/exploration.ipynb` | Short look at the raw extract and the hit label |

## Poster demo

`streamlit run app/streamlit_app.py` asks for genre, studio, budget, and a star-power percentile, then shows predicted revenue and hit probability. The two sidebar presets are the films in `fig09_hypothetical.png`. Star power is a percentile of this dataset's own career features, not an outside fame ranking.

## Repo map

```
src/            cleaning, leakage-safe features, models, SHAP, figures, report
app/            Streamlit demo
tests/          prior-film rules, franchise rules, time split, forbidden columns
notebooks/      exploration
reports/        generated results and figures
```
