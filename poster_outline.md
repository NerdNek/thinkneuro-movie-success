# Poster outline

**Title.** Evaluating studio branding with actor recognition vs intrinsic content to predict movie success

**Presenter.** Gaurav · [Affiliation]

**Format.** Landscape ePoster. If the conference template is a fixed size, keep this reading order and drop the era panel before the ROC panel. Suggested canvas: 48 × 36 in, or a 16:9 digital poster. Margins generous enough that the QR code is not on a fold.

**Color legend used in every panel.** Budget `#009E73`, branding (cast, director, studio, franchise) `#0072B2`, intrinsic content `#E69F00`. Hatched purple marks the post-release leakage check. The palette is the Okabe–Ito set.

## Header

- Title as above, one line if the template allows, otherwise break after "actor recognition".
- One-sentence question under the title: how much of a pre-release box-office prediction comes from studio branding and star power, and how much from the film itself?
- Leave an author line and a small methods footnote: TMDB 5000, films with reported budget and revenue, 2016 dollars, train before 2011-11-06, test n = 642.

## Left column — question, data, rules

1. **Objective.** Predict log real revenue and a hit (revenue ≥ 2× budget). Compare budget only, extrinsic, intrinsic, and combined feature sets.
2. **Extrinsic, leakage-safe.** Budget; top-3 billed actors' prior film count and prior mean revenue; director track record; major-studio family; franchise flag. Priors use films released on a strictly earlier date.
3. **Intrinsic.** Genres, runtime, release month and season, language, keyword topics, plot topics. Text models are fit on training rows only.
4. **Not used in the main models.** `vote_average`, `vote_count`, `popularity`. A hatched comparison shows how much those post-release signals inflate accuracy.
5. **Sample flow.** 4803 raw titles → 3210 modeling films (1916–2016).

Place `reports/figures/fig01_distribution.png` under this column.

## Center — prediction and explanation

1. `fig02_model_comparison.png`. Caption: held-out R² and AUC. Combined LightGBM R² = 0.508; hit AUC = 0.682. State the null and the always-hit F1 so the classification panel is not over-read.
2. `fig04_shap_importance.png` and `fig05_group_share.png`. Caption: of the combined model's group-level SHAP, budget is 51.6%, branding is 26.9%, and intrinsic content is 21.5%.
3. Optional if space remains: `fig03_roc.png`.

## Right column — the three extra analyses

1. `fig06_brand_premium.png`. Caption: setting all extrinsic features to the training median changes mean predicted revenue by $29.0 million. Removing branding and holding budget fixed changes it by $48.0 million (median $18.9 million). Say explicitly that the second number holds spend fixed.
2. `fig07_temporal_share.png`. Caption: each bar is a model trained only on earlier films. Ask whether the branding share is larger in the franchise era, and answer with the printed shares rather than with the hypothesis.
3. `fig09_hypothetical.png`. Caption: No-name indie horror → $20.8 million (65% hit); Star-studded studio film → $612.6 million (74% hit). This panel is the QR-code companion.

## Bottom strip

- **Results.** Paste the Results draft from `reports/results.md` (216 words).
- **Conclusions.** Paste the Conclusions draft (192 words).
- **Limitations, in one line under the conclusions.** TMDB selection and missing marketing spend; star power observed only inside this table; attributions are not causal because budget is chosen jointly with the cast and the brand.
- **QR code.** Point it at the Streamlit app (`streamlit run app/streamlit_app.py`) once that app is hosted. The app loads `models/poster_model.joblib` produced by `make all`.
- **Misses, if a methods judge will look closely.** `fig08_miss_analysis.png` belongs in an appendix panel or a backup slide, not in the main visual argument.

## Do not claim

- Do not say the model measures the causal return to hiring a star or to a studio logo.
- Do not quote the post-release AUC as something a producer could have known.
- Do not describe the SVD components as identified themes. They are variance directions in the training text.
- Do not treat the 2× rule as profit. Prints and advertising are not in the budget field.

## File map

All figures are 300 dpi PNGs in `reports/figures/`. The numbers in this outline were filled from the same run as `reports/results.md`.
