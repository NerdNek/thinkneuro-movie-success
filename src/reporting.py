"""Write results.md, metrics.json, and the poster outline from the fitted suite."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np

from src.config import FEATURE_SET_LABELS, FEATURE_SET_ORDER, REPORTS_DIR, ROOT


def _lookup(suite, feature_set, model, task):
    for row in suite["metrics"]:
        if row["feature_set"] == feature_set and row["model"] == model and row["task"] == task:
            return row
    raise KeyError((feature_set, model, task))


def _ci(row, metric) -> str:
    value = row["metrics"][metric]
    bounds = row["ci"].get(metric) or {}
    if bounds.get("low") is None:
        return f"{value:.3f}"
    return f"{value:.3f} (95% CI {bounds['low']:.3f}–{bounds['high']:.3f})"


def _cv(row) -> str:
    mean = row.get("cv_mean")
    std = row.get("cv_std")
    if mean is None or not np.isfinite(mean):
        return "—"
    if std is None or not np.isfinite(std):
        return f"{mean:.3f}"
    return f"{mean:.3f} ± {std:.3f}"


def money(value: float) -> str:
    sign = "−" if value < 0 else ""
    amount = abs(value)
    if amount >= 1_000_000_000:
        return f"{sign}${amount / 1_000_000_000:.2f} billion"
    if amount >= 1_000_000:
        return f"{sign}${amount / 1_000_000:.1f} million"
    return f"{sign}${amount:,.0f}"


def money_short(value: float) -> str:
    sign = "−" if value < 0 else ""
    amount = abs(value)
    if amount >= 1_000_000_000:
        return f"{sign}${amount / 1_000_000_000:.2f}B"
    if amount >= 1_000_000:
        return f"{sign}${amount / 1_000_000:.1f}M"
    return f"{sign}${amount:,.0f}"


def pct(value: float) -> str:
    return f"{100 * value:.1f}%"


def _words(text: str) -> int:
    return len(text.split())


def _metric_table(suite, task: str) -> str:
    metric = "r2" if task == "reg" else "auc"
    second = "rmse" if task == "reg" else "f1"
    second_name = "RMSE (log revenue)" if task == "reg" else "F1 at train-tuned threshold"
    cv_name = "CV R²" if task == "reg" else "CV AUC"
    header = f"| Feature set | Model | Test {metric.upper() if metric == 'auc' else 'R²'} | {second_name} | {cv_name} |"
    lines = [header, "|---|---|---|---|---|"]
    for feature_set in FEATURE_SET_ORDER:
        for model, label in (("linear", "Linear"), ("lightgbm", "LightGBM")):
            row = _lookup(suite, feature_set, model, task)
            second_value = row["metrics"][second]
            lines.append(
                f"| {FEATURE_SET_LABELS[feature_set]} | {label} | {_ci(row, metric)} | {second_value:.3f} | {_cv(row)} |"
            )
    return "\n".join(lines)


def _miss_lines(rows: list[dict]) -> str:
    lines = ["| Title | Year | Budget | Actual | Predicted |", "|---|---:|---:|---:|---:|"]
    for row in rows[:5]:
        lines.append(
            f"| {row['title']} | {row['year']} | {money_short(row['budget'])} | "
            f"{money_short(row['actual'])} | {money_short(row['predicted'])} |"
        )
    return "\n".join(lines)


def _pvalue(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def _paired_sentence(suite) -> str:
    paired = suite.get("paired") or {}
    ext_int = paired.get("extrinsic-intrinsic")
    comb_ext = paired.get("combined-extrinsic")
    parts = []
    if ext_int:
        low, high = ext_int["d_r2_ci"]
        parts.append(
            f"In a paired bootstrap on the same test films, extrinsic minus intrinsic R² was "
            f"{ext_int['d_r2']:+.3f} (95% CI {low:+.3f} to {high:+.3f}, {_pvalue(ext_int['p_r2'])})."
        )
    if comb_ext:
        low, high = comb_ext["d_r2_ci"]
        verdict = "not a statistically reliable gain" if low <= 0 <= high else "a statistically reliable gain"
        parts.append(
            f"Adding intrinsic content to the extrinsic set changed R² by {comb_ext['d_r2']:+.3f} "
            f"(95% CI {low:+.3f} to {high:+.3f}, {_pvalue(comb_ext['p_r2'])}), {verdict}."
        )
    return " ".join(parts)


def poster_results(suite) -> str:
    split = suite["split"]
    brand = suite["brand"]
    three = suite["shap"]["three_way"]
    combined = _lookup(suite, "combined", "lightgbm", "reg")
    extrinsic = _lookup(suite, "extrinsic", "lightgbm", "reg")
    intrinsic = _lookup(suite, "intrinsic", "lightgbm", "reg")
    budget = _lookup(suite, "budget_only", "lightgbm", "reg")
    combined_auc = _lookup(suite, "combined", "lightgbm", "clf")
    extrinsic_auc = _lookup(suite, "extrinsic", "lightgbm", "clf")
    intrinsic_auc = _lookup(suite, "intrinsic", "lightgbm", "clf")
    leak = _lookup(suite, "combined_postrelease", "lightgbm", "clf")
    base = suite["null_classification"]["test_hit_rate"]
    null_r2 = suite["null_regression"]["r2"]
    null_txt = "≈ 0" if abs(null_r2) < 0.005 else f"{null_r2:.3f}"
    text = (
        f"On the {split['n_test']} films released on or after {split['cutoff']}, "
        f"LightGBM using extrinsic and intrinsic features predicted log real revenue with "
        f"R² = {_ci(combined, 'r2')} and RMSE = {combined['metrics']['rmse']:.3f}. "
        f"Budget alone reached R² = {budget['metrics']['r2']:.3f}, the full extrinsic set "
        f"R² = {extrinsic['metrics']['r2']:.3f}, and intrinsic content "
        f"R² = {intrinsic['metrics']['r2']:.3f}, against a null R² {null_txt}. "
        f"For the hit rule (revenue at least twice budget; test base rate {pct(base)}), "
        f"combined AUC was {_ci(combined_auc, 'auc')}, compared with "
        f"{extrinsic_auc['metrics']['auc']:.3f} for extrinsic features and "
        f"{intrinsic_auc['metrics']['auc']:.3f} for intrinsic features. "
        f"{_paired_sentence(suite)} "
        f"Group-level SHAP on the combined revenue model (mean absolute value of each group's summed "
        f"contribution) attributed {pct(three['Budget'])} "
        f"to budget, {pct(three['Branding'])} to branding (cast, director, studio, and franchise), "
        f"and {pct(three['Intrinsic'])} to intrinsic content. "
        f"Setting every extrinsic feature to its training median changed mean predicted revenue by "
        f"{money(brand['mean_median_gap'])}. Holding budget fixed and zeroing branding features "
        f"changed it by {money(brand['mean_brand_gap'])} on average "
        f"(median {money(brand['median_brand_gap'])}). "
        f"Adding post-release votes and popularity lifted AUC to {leak['metrics']['auc']:.3f}; "
        f"that run is a leakage check, not a pre-release model."
    )
    return " ".join(text.split())


def _hit_sentence(suite) -> str:
    row = _lookup(suite, "combined", "lightgbm", "clf")
    auc = row["metrics"]["auc"]
    f1 = row["metrics"]["f1"]
    always = suite["null_classification"]["f1_always_hit"]
    base = suite["null_classification"]["test_hit_rate"]
    if f1 + 0.005 < always:
        return (
            f"Hit ranking is the weaker task: combined AUC is {auc:.3f}, and F1 does not "
            f"beat an always-hit rule at a {pct(base)} base rate. "
        )
    return f"Combined hit AUC is {auc:.3f} at a {pct(base)} base rate. "


def poster_conclusions(suite) -> str:
    three = suite["shap"]["three_way"]
    brand = suite["brand"]
    eras = [era for era in suite["temporal"] if not era.get("skipped")]
    films = suite["hypothetical"]
    indie, studio = films[0], films[1]
    if len(eras) >= 2:
        early = eras[0]["per_film"]["Branding"]["mean"]
        late = eras[-1]["per_film"]["Branding"]["mean"]
        if late - early > 0.03:
            era_sentence = (
                f"In walk-forward models the branding share rose from {pct(early)} in the "
                f"{eras[0]['era']} to {pct(late)} in the {eras[-1]['era']}."
            )
        elif early - late > 0.03:
            era_sentence = (
                f"In walk-forward models the branding share fell from {pct(early)} in the "
                f"{eras[0]['era']} to {pct(late)} in the {eras[-1]['era']}."
            )
        else:
            era_sentence = (
                f"In walk-forward models the branding share was {pct(early)} in the "
                f"{eras[0]['era']} and {pct(late)} in the {eras[-1]['era']}, not a jump in the later period."
            )
        weak = [era["era"] for era in eras if era.get("r2", 1.0) < 0.2]
        if weak:
            era_sentence += (
                f" The {' and '.join(weak)} model{'s' if len(weak) > 1 else ''} fit poorly (era R² below 0.2), "
                f"so read this as no evidence of a rise rather than a measured change."
            )
    else:
        era_sentence = "Too few early films were available for a stable era comparison."
    r_ext = _lookup(suite, "extrinsic", "lightgbm", "reg")["metrics"]["r2"]
    r_int = _lookup(suite, "intrinsic", "lightgbm", "reg")["metrics"]["r2"]
    if r_ext > r_int + 0.02:
        opening = "the extrinsic block predicts log revenue better than content alone"
    elif r_int > r_ext + 0.02:
        opening = "intrinsic content predicts log revenue better than the extrinsic block alone"
    else:
        opening = "the extrinsic and intrinsic blocks predict log revenue about equally on their own"
    text = (
        f"Pre-release revenue is predictable, and {opening}. "
        f"Inside the combined model, group-level SHAP is {pct(three['Budget'])} budget, "
        f"{pct(three['Branding'])} branding, and {pct(three['Intrinsic'])} intrinsic content, "
        f"so packaging, not plot, carries most of the prediction. "
        f"Cast, director, studio, and franchise still move the prediction once spend is held fixed, "
        f"by {money(brand['mean_brand_gap'])} on average "
        f"(median {money(brand['median_brand_gap'])}). "
        + _hit_sentence(suite)
        + f" {era_sentence} "
        f"The same model prices a no-name indie horror at {money(indie['revenue'])} "
        f"(hit probability {indie['hit_probability']:.0%}) and a star-studded Disney franchise film "
        f"at {money(studio['revenue'])} (hit probability {studio['hit_probability']:.0%}); "
        f"most of that gap reflects their {studio['budget'] / indie['budget']:.0f}× budget difference. "
        f"These are attributions inside a fitted model, not the causal effect of hiring a star "
        f"or buying a studio logo, because the budget was already chosen with those advantages in mind."
    )
    return " ".join(text.split())


def limitations(suite) -> str:
    sample = suite["sample"]
    return " ".join(
        f"""
        The TMDB 5000 extract is not a sample of all films. Requiring a reported budget and
        revenue of at least $1,000 leaves {sample['n_model']} of {sample['n_raw_movies']} titles,
        mostly studio films from the 1990s onward, and drops the $1–$250 placeholders TMDB uses
        for unknown money. Budgets in this file are often estimates and do not include prints
        and advertising, so the 2× revenue rule is a return on production cost rather than a
        profit. Star power is computed only from leading roles inside this same table: an actor's
        films outside the extract, or inside it but missing revenue, do not count, which pulls
        track records toward zero. The movies file has no collection field, so franchise labels
        use sequel keywords and earlier titles in the modeling table; a sequel whose original is
        missing from the table is under-counted. Inflation adjustment uses the annual U.S. CPI-U
        through {sample['cpi_target_year']} on worldwide receipts, which is a common-dollar
        conversion rather than a purchasing-power correction for each market. Keywords and
        overviews are projected with TF–IDF and SVD fit on the training period only, and the
        components are not themselves readable topics. SHAP shares and the median and brand-off
        counterfactuals describe the fitted model. They do not identify the effect of an
        intervention, and the budget coefficient absorbs decisions that were made because of
        the cast and the brand. The time split keeps later films out of training, but franchises
        still cross the cutoff. Post-release vote and popularity models are shown only to mark
        how much a leaky specification inflates accuracy.
        """.split()
    )


def _figure_index() -> str:
    rows = [
        ("fig01_distribution.png", "Sample", "Log real revenue and the hit rate by decade."),
        ("fig02_model_comparison.png", "Results", "Test R² and AUC by feature set, with bootstrap intervals."),
        ("fig03_roc.png", "Results", "ROC curves for the LightGBM hit classifiers."),
        ("fig04_shap_importance.png", "Results", "Largest mean |SHAP| features, colored by group."),
        ("fig05_group_share.png", "Results", "Budget vs branding vs intrinsic explanation shares."),
        ("fig06_brand_premium.png", "Results", "Median-extrinsic and budget-held brand-off counterfactuals."),
        ("fig07_temporal_share.png", "Results", "Walk-forward explanation shares by era."),
        ("fig08_miss_analysis.png", "Results", "Over-predicted flops and under-predicted hits."),
        ("fig09_hypothetical.png", "Demo", "Indie horror versus a star-studded studio film."),
    ]
    lines = ["| File | Poster panel | Reads as |", "|---|---|---|"]
    for name, panel, reads in rows:
        lines.append(f"| `reports/figures/{name}` | {panel} | {reads} |")
    return "\n".join(lines)


def write_results(suite) -> None:
    sample = suite["sample"]
    split = suite["split"]
    brand = suite["brand"]
    results = poster_results(suite)
    conclusions = poster_conclusions(suite)
    limits = limitations(suite)
    suite["poster_word_counts"] = {"results": _words(results), "conclusions": _words(conclusions)}
    medians = brand["train_medians"]
    era_lines = ["| Era | Train n | Era n | Era R² | Budget | Branding | Intrinsic |", "|---|---:|---:|---:|---:|---:|---:|"]
    for era in suite["temporal"]:
        if era.get("skipped"):
            era_lines.append(
                f"| {era['era']} | {era['n_train']} | {era['n_era']} | — | — | — | — |"
            )
            continue
        per = era["per_film"]
        era_lines.append(
            f"| {era['era']} | {era['n_train']} | {era['n_era']} | {era['r2']:.3f} | "
            f"{pct(per['Budget']['mean'])} | {pct(per['Branding']['mean'])} | {pct(per['Intrinsic']['mean'])} |"
        )
    funnel = ["| Step | Rows | Note |", "|---|---:|---|"]
    for step in sample["funnel"]:
        note = step["note"].replace("|", "/")
        funnel.append(f"| {step['step']} | {step['n']} | {note} |")
    hypo = ["| Film | Budget | Studio | Franchise | Predicted revenue | Hit probability |", "|---|---:|---|---|---:|---:|"]
    for film in suite["hypothetical"]:
        hypo.append(
            f"| {film['name']} | {money_short(film['budget'])} | {film['studio']} | "
            f"{'yes' if film['franchise'] else 'no'} | {money_short(film['revenue'])} | "
            f"{film['hit_probability']:.1%} |"
        )
    versions = ", ".join(f"{name} {version}" for name, version in suite["versions"].items())
    body = f"""# Evaluating studio branding with actor recognition vs intrinsic content to predict movie success

Generated {suite['generated_at']}. Dollars are {sample['cpi_target_year']} CPI-U unless noted. The regression target is the natural log of inflation-adjusted revenue. A hit is nominal revenue at least twice nominal budget.

## Sample

The modeling table keeps films with a parseable release date, Released status, and nominal budget and revenue of at least $1,000. That leaves **{sample['n_model']}** films from {sample['year_min']} to {sample['year_max']} (hit rate {pct(sample['hit_rate'])}). {pct(sample['major_rate'])} have a major or mini-major studio in the fixed family list, and {pct(sample['franchise_rate'])} are flagged as franchise entries. The median top-cast prior leading-role count in the training period is {medians.get('cast_prior_film_count', float('nan')):.2f}; the median franchise flag is {medians.get('is_franchise', float('nan')):.0f} and the median major-studio flag is {medians.get('is_major_studio', float('nan')):.0f}.

{chr(10).join(funnel)}

## Features and leakage rules

Extrinsic features are log real budget; the top-three billed actors' prior leading-role count and prior mean log real revenue; the director's prior film count, prior mean log real revenue, and prior hit rate; a fixed list of studio families; and a franchise flag. Cast, director, and franchise statistics use only films with a strictly earlier release date. Same-day releases do not see each other, and a film never enters its own features. Intrinsic features are multi-hot genres, runtime, release-month sine and cosine, summer and holiday indicators, original language, overview length, and TF–IDF + SVD projections of keywords and of the plot overview. Those projections are fit on the training rows of each model fit, including each cross-validation fold. `vote_average`, `vote_count`, and `popularity` are excluded from every model except the hatched post-release comparison.

This Kaggle extract has no `belongs_to_collection` column. Franchise links therefore use sequel, prequel, and reboot keywords plus a title rule that fires only when an earlier film in the modeling table matches. The first film in a series is not flagged.

## Validation

Training films are those released before **{split['cutoff']}** (n = {split['n_train']}, {split['train_year_min']}–{split['train_year_max']}). Test films are released on or after that date (n = {split['n_test']}, {split['test_year_min']}–{split['test_year_max']}). Inside the training period, a 5-fold expanding time split refits the text model and retunes regularization on each prefix. The reported cross-validation number is the mean ± standard deviation of validation R² or AUC. Test intervals are percentile bootstrap intervals (1,000 resamples of the test films) around predictions from the model fit on the full training period. The classification threshold maximizes F1 on the latest 15% of each training fit and is then frozen; it is not chosen on the test set. The linear baseline is ridge regression or L2 logistic regression with that same time-ordered penalty search. LightGBM uses early stopping on the same tail, then refits on all training rows with the selected number of trees.

## Regression (log real revenue)

Null model, predicting the training-mean log revenue: R² = {suite['null_regression']['r2']:.3f}, RMSE = {suite['null_regression']['rmse']:.3f}.

{_metric_table(suite, "reg")}

LightGBM median absolute percentage error on the combined model is {pct(_lookup(suite, "combined", "lightgbm", "reg")["metrics"]["medape"])}.

## Hit classification

Test base rate {pct(suite['null_classification']['test_hit_rate'])}. An always-hit classifier has F1 = {suite['null_classification']['f1_always_hit']:.3f} and AUC = 0.50. F1 below that baseline can still accompany a useful ranking; AUC is the primary classification metric.

{_metric_table(suite, "clf")}

## Explanation

On the combined LightGBM regressor, the group-level SHAP share (mean absolute value of each group's summed SHAP, so a group is not rewarded for having more columns) is budget {pct(suite['shap']['three_way']['Budget'])}, branding {pct(suite['shap']['three_way']['Branding'])}, and intrinsic content {pct(suite['shap']['three_way']['Intrinsic'])}. The mean of the per-film shares is budget {pct(suite['shap']['per_film_three_way']['Budget'])}, branding {pct(suite['shap']['per_film_three_way']['Branding'])}, intrinsic {pct(suite['shap']['per_film_three_way']['Intrinsic'])}. Dollarized SHAP (mean change in predicted dollars from removing that group's log-revenue contribution) is budget {money(brand['shap_dollar_mean']['Budget'])}, branding {money(brand['shap_dollar_mean']['Branding'])}, intrinsic {money(brand['shap_dollar_mean']['Intrinsic'])}. Because the exponential is nonlinear, those dollar gaps are not an additive partition of predicted revenue.

Largest features by mean |SHAP|:

| Feature | Group | Mean abs SHAP | Share |
|---|---|---:|---:|
"""
    for row in suite["shap"]["top"][:12]:
        body += (
            f"| `{row['feature']}` | {row['subgroup']} | {row['mean_abs']:.4f} | {pct(row['share'])} |\n"
        )
    body += f"""
## Brand premium

**Median-extrinsic counterfactual (the specified contrast).** Every extrinsic feature, including log budget, is set to its training-period median. Mean predicted test revenue moves from {money(brand['mean_predicted'])} to {money(brand['mean_at_median_extrinsic'])}, a mean gap of {money(brand['mean_median_gap'])} (median film gap {money(brand['median_median_gap'])}). The share of test films whose prediction falls is {pct(brand['share_positive_median_gap'])}. Training medians of the main extrinsic features are listed below; a median of 0 means the typical training film is a debut on that feature, so the counterfactual removes above-typical track record rather than moving every film to a middling star.

| Feature | Training median |
|---|---:|
"""
    for name, value in medians.items():
        body += f"| `{name}` | {value:.3f} |\n"
    body += f"""
**Brand-off counterfactual (budget held fixed).** Cast, director, studio, and franchise features are set to 0 and log budget is left at the film's own value. Mean predicted revenue is {money(brand['mean_brand_off'])}. The mean gap relative to the observed-feature prediction is {money(brand['mean_brand_gap'])} (median {money(brand['median_brand_gap'])}). This is the average predicted-dollar difference associated with recognizable branding at the observed budget. It is not an estimate of what would happen if a studio fired its stars and kept the same spend.

## Eras

Each row is a new model trained only on films from before the era and explained on films inside the era. Shares are the mean across films of that group's fraction of |SHAP|, with the era's own fit.

{chr(10).join(era_lines)}

## Largest misses

Over-predictions are films whose predicted log revenue most exceeds the outcome (the model was too high). Under-predictions are the reverse, including surprise hits.

### Over-predictions

{_miss_lines(suite["misses"]["over"])}

### Under-predictions

{_miss_lines(suite["misses"]["under"])}

## Hypothetical films

Both films are scored by the combined pre-release models. Star power is a percentile of the training career-feature distribution, not an external celebrity index. Neither title was in the training table.

{chr(10).join(hypo)}

{films_blurb(suite)}

## Poster draft: Results

{_words(results)} words.

{results}

## Poster draft: Conclusions

{_words(conclusions)} words.

{conclusions}

## Limitations

{limits}

## Figures

{_figure_index()}

## Software

Python {suite['python']}. Packages: {versions}. Random seed 42. LightGBM is fit with one thread and `deterministic=True`.
"""
    path = REPORTS_DIR / "results.md"
    path.write_text(body)
    print(f"Wrote {path} (results {_words(results)} words, conclusions {_words(conclusions)} words)")


def films_blurb(suite) -> str:
    lines = []
    for film in suite["hypothetical"]:
        lines.append(f"- **{film['name']}.** {film['blurb']}")
    return "\n".join(lines)


def write_metrics_json(suite) -> None:
    slim_metrics = []
    for row in suite["metrics"]:
        slim_metrics.append(
            {
                "feature_set": row["feature_set"],
                "model": row["model"],
                "task": row["task"],
                "metrics": row["metrics"],
                "ci": row["ci"],
                "cv_mean": row.get("cv_mean"),
                "cv_std": row.get("cv_std"),
                "n_features": row["n_features"],
                "detail": row["detail"],
            }
        )
    payload = {
        "generated_at": suite["generated_at"],
        "sample": suite["sample"],
        "split": suite["split"],
        "null_regression": suite["null_regression"],
        "null_classification": suite["null_classification"],
        "metrics": slim_metrics,
        "paired_bootstrap": suite.get("paired", {}),
        "shap": {
            "three_way": suite["shap"]["three_way"],
            "family_share": suite["shap"]["family_share"],
            "subgroup_share": suite["shap"]["subgroup_share"],
            "per_film_three_way": suite["shap"]["per_film_three_way"],
            "top": suite["shap"]["top"][:15],
        },
        "brand": {
            key: value
            for key, value in suite["brand"].items()
            if key not in {"median_gap", "brand_gap", "predicted_dollars"}
        },
        "temporal": [
            {key: value for key, value in era.items() if key != "per_film"}
            | ({"per_film": era["per_film"]} if "per_film" in era else {})
            for era in suite["temporal"]
        ],
        "misses": suite["misses"],
        "hypothetical": suite["hypothetical"],
        "poster_word_counts": suite.get("poster_word_counts", {}),
        "versions": suite["versions"],
    }
    path = REPORTS_DIR / "metrics.json"
    path.write_text(json.dumps(payload, indent=2, default=_json_default))
    print(f"Wrote {path}")


def _json_default(value):
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Cannot serialize {type(value)}")


def write_poster_outline(suite) -> None:
    split = suite["split"]
    three = suite["shap"]["three_way"]
    brand = suite["brand"]
    films = suite["hypothetical"]
    combined = _lookup(suite, "combined", "lightgbm", "reg")
    combined_auc = _lookup(suite, "combined", "lightgbm", "clf")
    text = f"""# Poster outline

**Title.** Evaluating studio branding with actor recognition vs intrinsic content to predict movie success

**Presenter.** Gaurav · [Affiliation]

**Format.** Landscape ePoster. If the conference template is a fixed size, keep this reading order and drop the era panel before the ROC panel. Suggested canvas: 48 × 36 in, or a 16:9 digital poster. Margins generous enough that the QR code is not on a fold.

**Color legend used in every panel.** Budget `#009E73`, branding (cast, director, studio, franchise) `#0072B2`, intrinsic content `#E69F00`. Hatched purple marks the post-release leakage check. The palette is the Okabe–Ito set.

## Header

- Title as above, one line if the template allows, otherwise break after "actor recognition".
- One-sentence question under the title: how much of a pre-release box-office prediction comes from studio branding and star power, and how much from the film itself?
- Leave an author line and a small methods footnote: TMDB 5000, films with reported budget and revenue, {suite['sample']['cpi_target_year']} dollars, train before {split['cutoff']}, test n = {split['n_test']}.

## Left column — question, data, rules

1. **Objective.** Predict log real revenue and a hit (revenue ≥ 2× budget). Compare budget only, extrinsic, intrinsic, and combined feature sets.
2. **Extrinsic, leakage-safe.** Budget; top-3 billed actors' prior film count and prior mean revenue; director track record; major-studio family; franchise flag. Priors use films released on a strictly earlier date.
3. **Intrinsic.** Genres, runtime, release month and season, language, keyword topics, plot topics. Text models are fit on training rows only.
4. **Not used in the main models.** `vote_average`, `vote_count`, `popularity`. A hatched comparison shows how much those post-release signals inflate accuracy.
5. **Sample flow.** {suite['sample']['n_raw_movies']} raw titles → {suite['sample']['n_model']} modeling films ({suite['sample']['year_min']}–{suite['sample']['year_max']}).

Place `reports/figures/fig01_distribution.png` under this column.

## Center — prediction and explanation

1. `fig02_model_comparison.png`. Caption: held-out R² and AUC. Combined LightGBM R² = {combined['metrics']['r2']:.3f}; hit AUC = {combined_auc['metrics']['auc']:.3f}. State the null and the always-hit F1 so the classification panel is not over-read.
2. `fig04_shap_importance.png` and `fig05_group_share.png`. Caption: of the combined model's group-level SHAP, budget is {pct(three['Budget'])}, branding is {pct(three['Branding'])}, and intrinsic content is {pct(three['Intrinsic'])}.
3. Optional if space remains: `fig03_roc.png`.

## Right column — the three extra analyses

1. `fig06_brand_premium.png`. Caption: setting all extrinsic features to the training median changes mean predicted revenue by {money(brand['mean_median_gap'])}. Removing branding and holding budget fixed changes it by {money(brand['mean_brand_gap'])} (median {money(brand['median_brand_gap'])}). Say explicitly that the second number holds spend fixed.
2. `fig07_temporal_share.png`. Caption: each bar is a model trained only on earlier films. Ask whether the branding share is larger in the franchise era, and answer with the printed shares rather than with the hypothesis.
3. `fig09_hypothetical.png`. Caption: {films[0]['name']} → {money(films[0]['revenue'])} ({films[0]['hit_probability']:.0%} hit); {films[1]['name']} → {money(films[1]['revenue'])} ({films[1]['hit_probability']:.0%} hit). This panel is the QR-code companion.

## Bottom strip

- **Results.** Paste the Results draft from `reports/results.md` ({suite.get('poster_word_counts', {}).get('results', '—')} words).
- **Conclusions.** Paste the Conclusions draft ({suite.get('poster_word_counts', {}).get('conclusions', '—')} words).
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
"""
    path = ROOT / "poster_outline.md"
    path.write_text(text)
    print(f"Wrote {path}")


def stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
