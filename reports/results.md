# Evaluating studio branding with actor recognition vs intrinsic content to predict movie success

Generated 2026-11-29 03:56 UTC. Dollars are 2016 CPI-U unless noted. The regression target is the natural log of inflation-adjusted revenue. A hit is nominal revenue at least twice nominal budget.

## Sample

The modeling table keeps films with a parseable release date, Released status, and nominal budget and revenue of at least $1,000. That leaves **3210** films from 1916 to 2016 (hit rate 56.2%). 62.7% have a major or mini-major studio in the fixed family list, and 9.6% are flagged as franchise entries. The median top-cast prior leading-role count in the training period is 2.00; the median franchise flag is 0 and the median major-studio flag is 1.

| Step | Rows | Note |
|---|---:|---|
| movies file | 4803 | Raw tmdb_5000_movies.csv rows. |
| credits file | 4803 | Raw tmdb_5000_credits.csv rows. |
| merged on movie id | 4803 |  |
| collection field | 0 | belongs_to_collection is not in the TMDB 5000 movies file. Franchise uses keywords and prior titles. |
| dated releases | 4802 | Dropped rows with no parseable release date. |
| released status | 4794 | Dropped rumored and post-production rows. |
| reported budget and revenue | 3210 | Kept nominal budget >= 1000 and revenue >= 1000. |

## Features and leakage rules

Extrinsic features are log real budget; the top-three billed actors' prior leading-role count and prior mean log real revenue; the director's prior film count, prior mean log real revenue, and prior hit rate; a fixed list of studio families; and a franchise flag. Cast, director, and franchise statistics use only films with a strictly earlier release date. Same-day releases do not see each other, and a film never enters its own features. Intrinsic features are multi-hot genres, runtime, release-month sine and cosine, summer and holiday indicators, original language, overview length, and TF–IDF + SVD projections of keywords and of the plot overview. Those projections are fit on the training rows of each model fit, including each cross-validation fold. `vote_average`, `vote_count`, and `popularity` are excluded from every model except the hatched post-release comparison.

This Kaggle extract has no `belongs_to_collection` column. Franchise links therefore use sequel, prequel, and reboot keywords plus a title rule that fires only when an earlier film in the modeling table matches. The first film in a series is not flagged.

## Validation

Training films are those released before **2011-11-06** (n = 2568, 1916–2011). Test films are released on or after that date (n = 642, 2011–2016). Inside the training period, a 5-fold expanding time split refits the text model and retunes regularization on each prefix. The reported cross-validation number is the mean ± standard deviation of validation R² or AUC. Test intervals are percentile bootstrap intervals (1,000 resamples of the test films) around predictions from the model fit on the full training period. The classification threshold maximizes F1 on the latest 15% of each training fit and is then frozen; it is not chosen on the test set. The linear baseline is ridge regression or L2 logistic regression with that same time-ordered penalty search. LightGBM uses early stopping on the same tail, then refits on all training rows with the selected number of trees.

## Regression (log real revenue)

Null model, predicting the training-mean log revenue: R² = -0.000, RMSE = 1.914.

| Feature set | Model | Test R² | RMSE (log revenue) | CV R² |
|---|---|---|---|---|
| Budget only | Linear | 0.457 (95% CI 0.385–0.520) | 1.410 | 0.315 ± 0.130 |
| Budget only | LightGBM | 0.424 (95% CI 0.352–0.491) | 1.452 | 0.294 ± 0.164 |
| Extrinsic | Linear | 0.505 (95% CI 0.446–0.562) | 1.346 | 0.355 ± 0.163 |
| Extrinsic | LightGBM | 0.474 (95% CI 0.399–0.538) | 1.388 | 0.369 ± 0.144 |
| Intrinsic | Linear | 0.283 (95% CI 0.206–0.355) | 1.620 | 0.224 ± 0.095 |
| Intrinsic | LightGBM | 0.294 (95% CI 0.226–0.358) | 1.608 | 0.211 ± 0.112 |
| Combined | Linear | 0.497 (95% CI 0.430–0.559) | 1.357 | 0.368 ± 0.128 |
| Combined | LightGBM | 0.508 (95% CI 0.432–0.575) | 1.343 | 0.395 ± 0.151 |
| Combined + post-release | Linear | 0.642 (95% CI 0.588–0.691) | 1.145 | 0.559 ± 0.132 |
| Combined + post-release | LightGBM | 0.650 (95% CI 0.599–0.695) | 1.132 | 0.569 ± 0.132 |

LightGBM median absolute percentage error on the combined model is 54.5%.

## Hit classification

Test base rate 60.9%. An always-hit classifier has F1 = 0.757 and AUC = 0.50. F1 below that baseline can still accompany a useful ranking; AUC is the primary classification metric.

| Feature set | Model | Test AUC | F1 at train-tuned threshold | CV AUC |
|---|---|---|---|---|
| Budget only | Linear | 0.456 (95% CI 0.412–0.502) | 0.757 | 0.493 ± 0.053 |
| Budget only | LightGBM | 0.532 (95% CI 0.485–0.577) | 0.757 | 0.530 ± 0.040 |
| Extrinsic | Linear | 0.666 (95% CI 0.623–0.710) | 0.748 | 0.604 ± 0.033 |
| Extrinsic | LightGBM | 0.679 (95% CI 0.633–0.722) | 0.738 | 0.587 ± 0.016 |
| Intrinsic | Linear | 0.615 (95% CI 0.568–0.657) | 0.748 | 0.591 ± 0.045 |
| Intrinsic | LightGBM | 0.621 (95% CI 0.576–0.665) | 0.729 | 0.577 ± 0.046 |
| Combined | Linear | 0.671 (95% CI 0.626–0.712) | 0.755 | 0.637 ± 0.040 |
| Combined | LightGBM | 0.682 (95% CI 0.636–0.724) | 0.744 | 0.609 ± 0.046 |
| Combined + post-release | Linear | 0.836 (95% CI 0.804–0.868) | 0.806 | 0.787 ± 0.035 |
| Combined + post-release | LightGBM | 0.831 (95% CI 0.797–0.861) | 0.801 | 0.804 ± 0.035 |

## Explanation

On the combined LightGBM regressor, the group-level SHAP share (mean absolute value of each group's summed SHAP, so a group is not rewarded for having more columns) is budget 51.6%, branding 26.9%, and intrinsic content 21.5%. The mean of the per-film shares is budget 48.3%, branding 28.5%, intrinsic 23.2%. Dollarized SHAP (mean change in predicted dollars from removing that group's log-revenue contribution) is budget $45.1 million, branding $15.6 million, intrinsic $18.9 million. Because the exponential is nonlinear, those dollar gaps are not an additive partition of predicted revenue.

Largest features by mean |SHAP|:

| Feature | Group | Mean abs SHAP | Share |
|---|---|---:|---:|
| `log_budget` | Budget | 0.7193 | 27.9% |
| `n_major_studios` | Studio | 0.2716 | 10.5% |
| `runtime` | Runtime | 0.1476 | 5.7% |
| `kw_svd_01` | Keywords | 0.0893 | 3.5% |
| `kw_svd_03` | Keywords | 0.0736 | 2.9% |
| `is_major_studio` | Studio | 0.0635 | 2.5% |
| `kw_svd_11` | Keywords | 0.0591 | 2.3% |
| `month_cos` | Timing | 0.0584 | 2.3% |
| `genre_drama` | Genre | 0.0567 | 2.2% |
| `director_prior_mean_log_revenue` | Director | 0.0515 | 2.0% |
| `kw_svd_06` | Keywords | 0.0479 | 1.9% |
| `cast_prior_film_count` | Cast | 0.0476 | 1.8% |

## Brand premium

**Median-extrinsic counterfactual (the specified contrast).** Every extrinsic feature, including log budget, is set to its training-period median. Mean predicted test revenue moves from $110.4 million to $81.4 million, a mean gap of $29.0 million (median film gap −$9.0 million). The share of test films whose prediction falls is 44.4%. Training medians of the main extrinsic features are listed below; a median of 0 means the typical training film is a debut on that feature, so the counterfactual removes above-typical track record rather than moving every film to a middling star.

| Feature | Training median |
|---|---:|
| `log_budget` | 17.420 |
| `is_major_studio` | 1.000 |
| `n_major_studios` | 1.000 |
| `is_franchise` | 0.000 |
| `is_sequel_keyword` | 0.000 |
| `has_title_link` | 0.000 |
| `cast_prior_film_count` | 2.000 |
| `cast_prior_mean_log_revenue` | 12.114 |
| `cast_experienced_share` | 0.667 |
| `director_prior_film_count` | 1.000 |
| `director_prior_mean_log_revenue` | 16.187 |
| `director_prior_hit_rate` | 0.000 |

**Brand-off counterfactual (budget held fixed).** Cast, director, studio, and franchise features are set to 0 and log budget is left at the film's own value. Mean predicted revenue is $62.4 million. The mean gap relative to the observed-feature prediction is $48.0 million (median $18.9 million). This is the average predicted-dollar difference associated with recognizable branding at the observed budget. It is not an estimate of what would happen if a studio fired its stars and kept the same spend.

## Eras

Each row is a new model trained only on films from before the era and explained on films inside the era. Shares are the mean across films of that group's fraction of |SHAP|, with the era's own fit.

| Era | Train n | Era n | Era R² | Budget | Branding | Intrinsic |
|---|---:|---:|---:|---:|---:|---:|
| 1980s | 200 | 204 | -0.141 | 26.8% | 31.5% | 41.7% |
| 1990s | 404 | 535 | 0.156 | 18.0% | 34.7% | 47.3% |
| 2000s | 939 | 1327 | 0.419 | 36.6% | 24.7% | 38.7% |
| 2010–2016 | 2266 | 944 | 0.500 | 49.4% | 26.2% | 24.4% |

## Largest misses

Over-predictions are films whose predicted log revenue most exceeds the outcome (the model was too high). Under-predictions are the reverse, including surprise hits.

### Over-predictions

| Title | Year | Budget | Actual | Predicted |
|---|---:|---:|---:|---:|
| The Adventurer: The Curse of the Midas Box | 2013 | $25.8M | $6,593 | $88.5M |
| Mi America | 2015 | $2.1M | $3,372 | $6.6M |
| Foodfight! | 2012 | $67.9M | $77,051 | $141.5M |
| Strangerland | 2015 | $10.1M | $17,693 | $11.2M |
| Maniac | 2012 | $6.3M | $32,492 | $11.5M |

### Under-predictions

| Title | Year | Budget | Actual | Predicted |
|---|---:|---:|---:|---:|
| A Haunted House | 2013 | $2.6M | $62.0M | $1.6M |
| The Prince | 2014 | $18.3M | $270.3M | $9.4M |
| The Iron Lady | 2011 | $13.9M | $122.7M | $8.1M |
| Unfriended | 2015 | $1.0M | $63.7M | $4.3M |
| The Imitation Game | 2014 | $14.2M | $236.8M | $17.0M |

## Hypothetical films

Both films are scored by the combined pre-release models. Star power is a percentile of the training career-feature distribution, not an external celebrity index. Neither title was in the training table.

| Film | Budget | Studio | Franchise | Predicted revenue | Hit probability |
|---|---:|---|---|---:|---:|
| No-name indie horror | $2.0M | Independent | no | $20.8M | 65.0% |
| Star-studded studio film | $180.0M | Disney | yes | $612.6M | 74.5% |

- **No-name indie horror.** October horror, $2M, debut cast and director, no major studio, no franchise.
- **Star-studded studio film.** June action-adventure, $180M, Disney, franchise entry, cast at the training 95th percentile.

## Poster draft: Results

216 words.

On the 642 films released on or after 2011-11-06, LightGBM using extrinsic and intrinsic features predicted log real revenue with R² = 0.508 (95% CI 0.432–0.575) and RMSE = 1.343. Budget alone reached R² = 0.424, the full extrinsic set R² = 0.474, and intrinsic content R² = 0.294, against a null R² ≈ 0. For the hit rule (revenue at least twice budget; test base rate 60.9%), combined AUC was 0.682 (95% CI 0.636–0.724), compared with 0.679 for extrinsic features and 0.621 for intrinsic features. In a paired bootstrap on the same test films, extrinsic minus intrinsic R² was +0.180 (95% CI +0.107 to +0.245, p < 0.001). Adding intrinsic content to the extrinsic set changed R² by +0.034 (95% CI -0.011 to +0.079, p = 0.130), not a statistically reliable gain. Group-level SHAP on the combined revenue model (mean absolute value of each group's summed contribution) attributed 51.6% to budget, 26.9% to branding (cast, director, studio, and franchise), and 21.5% to intrinsic content. Setting every extrinsic feature to its training median changed mean predicted revenue by $29.0 million. Holding budget fixed and zeroing branding features changed it by $48.0 million on average (median $18.9 million). Adding post-release votes and popularity lifted AUC to 0.831; that run is a leakage check, not a pre-release model.

## Poster draft: Conclusions

192 words.

Pre-release revenue is predictable, and the extrinsic block predicts log revenue better than content alone. Inside the combined model, group-level SHAP is 51.6% budget, 26.9% branding, and 21.5% intrinsic content, so packaging, not plot, carries most of the prediction. Cast, director, studio, and franchise still move the prediction once spend is held fixed, by $48.0 million on average (median $18.9 million). Hit ranking is the weaker task: combined AUC is 0.682, and F1 does not beat an always-hit rule at a 60.9% base rate. In walk-forward models the branding share fell from 31.5% in the 1980s to 26.2% in the 2010–2016. The 1980s and 1990s models fit poorly (era R² below 0.2), so read this as no evidence of a rise rather than a measured change. The same model prices a no-name indie horror at $20.8 million (hit probability 65%) and a star-studded Disney franchise film at $612.6 million (hit probability 74%); most of that gap reflects their 90× budget difference. These are attributions inside a fitted model, not the causal effect of hiring a star or buying a studio logo, because the budget was already chosen with those advantages in mind.

## Limitations

The TMDB 5000 extract is not a sample of all films. Requiring a reported budget and revenue of at least $1,000 leaves 3210 of 4803 titles, mostly studio films from the 1990s onward, and drops the $1–$250 placeholders TMDB uses for unknown money. Budgets in this file are often estimates and do not include prints and advertising, so the 2× revenue rule is a return on production cost rather than a profit. Star power is computed only from leading roles inside this same table: an actor's films outside the extract, or inside it but missing revenue, do not count, which pulls track records toward zero. The movies file has no collection field, so franchise labels use sequel keywords and earlier titles in the modeling table; a sequel whose original is missing from the table is under-counted. Inflation adjustment uses the annual U.S. CPI-U through 2016 on worldwide receipts, which is a common-dollar conversion rather than a purchasing-power correction for each market. Keywords and overviews are projected with TF–IDF and SVD fit on the training period only, and the components are not themselves readable topics. SHAP shares and the median and brand-off counterfactuals describe the fitted model. They do not identify the effect of an intervention, and the budget coefficient absorbs decisions that were made because of the cast and the brand. The time split keeps later films out of training, but franchises still cross the cutoff. Post-release vote and popularity models are shown only to mark how much a leaky specification inflates accuracy.

## Figures

| File | Poster panel | Reads as |
|---|---|---|
| `reports/figures/fig01_distribution.png` | Sample | Log real revenue and the hit rate by decade. |
| `reports/figures/fig02_model_comparison.png` | Results | Test R² and AUC by feature set, with bootstrap intervals. |
| `reports/figures/fig03_roc.png` | Results | ROC curves for the LightGBM hit classifiers. |
| `reports/figures/fig04_shap_importance.png` | Results | Largest mean |SHAP| features, colored by group. |
| `reports/figures/fig05_group_share.png` | Results | Budget vs branding vs intrinsic explanation shares. |
| `reports/figures/fig06_brand_premium.png` | Results | Median-extrinsic and budget-held brand-off counterfactuals. |
| `reports/figures/fig07_temporal_share.png` | Results | Walk-forward explanation shares by era. |
| `reports/figures/fig08_miss_analysis.png` | Results | Over-predicted flops and under-predicted hits. |
| `reports/figures/fig09_hypothetical.png` | Demo | Indie horror versus a star-studded studio film. |

## Software

Python 3.12.15. Packages: numpy 2.5.5, pandas 3.1.1, scikit-learn 1.9.1, lightgbm 4.7.0, shap 0.54.1, matplotlib 3.11.2, streamlit 1.67.0. Random seed 42. LightGBM is fit with one thread and `deterministic=True`.
