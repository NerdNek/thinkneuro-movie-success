"""Run the full poster pipeline: data, models, figures, and written results."""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from importlib.metadata import version

import joblib
import numpy as np
import pandas as pd

from src.analyses import brand_premium, hypotheticals, miss_table, temporal_shares
from src.cleaning import load_movies_and_credits
from src.config import CACHE_DIR, CPI_TARGET_YEAR, DATA_PROCESSED, FIG_DIR, MODELS_DIR, REPORTS_DIR, SEED
from src.download import ensure_raw_data
from src.explain import summarize_shap, tree_shap
from src.features import (
    columns_for,
    compute_career_features,
    compute_franchise_features,
    studio_features,
    time_split,
)
from src.modeling import cross_validate, evaluate_test_suite, paired_bootstrap
from src.plotting import write_figures
from src.reporting import stamp, write_metrics_json, write_poster_outline, write_results

CACHE_PATH = CACHE_DIR / "suite.joblib"


def seed_everything() -> None:
    np.random.seed(SEED)


def _versions() -> dict[str, str]:
    names = [
        "numpy",
        "pandas",
        "scikit-learn",
        "lightgbm",
        "shap",
        "matplotlib",
        "streamlit",
    ]
    found = {}
    for name in names:
        try:
            found[name] = version(name)
        except Exception:
            found[name] = "not installed"
    return found


def _distribution(frame: pd.DataFrame) -> dict:
    log10_revenue = np.log10(frame["revenue_real"].to_numpy(dtype=float))

    def decade_label(year: int) -> str:
        if year < 1970:
            return "Pre-1970"
        if year >= 2010:
            return "2010s"
        return f"{(year // 10) * 10}s"

    order = ["Pre-1970", "1970s", "1980s", "1990s", "2000s", "2010s"]
    labeled = frame["release_year"].map(decade_label)
    decades = []
    for label in order:
        mask = labeled == label
        if not mask.any():
            continue
        decades.append(
            {
                "label": label,
                "n": int(mask.sum()),
                "hit_rate": float(frame.loc[mask, "is_hit"].mean()),
            }
        )
    return {
        "log10_revenue": log10_revenue,
        "median_log10": float(np.median(log10_revenue)),
        "decades": decades,
    }


def _miss_scatter(predictions: pd.DataFrame, misses: dict) -> dict:
    actual = predictions["revenue_real"].to_numpy(dtype=float)
    predicted = np.exp(predictions["pred_reg_combined"].to_numpy(dtype=float))
    highlight = {row["title"] for row in misses["over"][:4]} | {row["title"] for row in misses["under"][:4]}
    labels = []
    over_actual, over_predicted, under_actual, under_predicted = [], [], [], []
    over_titles = {row["title"] for row in misses["over"][:4]}
    under_titles = {row["title"] for row in misses["under"][:4]}
    for title, actual_value, predicted_value in zip(predictions["title"], actual, predicted, strict=True):
        if title not in highlight:
            continue
        short = title if len(title) <= 24 else title[:22] + "…"
        labels.append((short, float(actual_value), float(predicted_value)))
        if title in over_titles:
            over_actual.append(float(actual_value))
            over_predicted.append(float(predicted_value))
        if title in under_titles:
            under_actual.append(float(actual_value))
            under_predicted.append(float(predicted_value))
    return {
        "actual": actual,
        "predicted": predicted,
        "over_actual": over_actual,
        "over_predicted": over_predicted,
        "under_actual": under_actual,
        "under_predicted": under_predicted,
        "labels": labels,
    }


def _sample_block(frame, funnel, train, test, cutoff) -> dict:
    major = np.array([studio_features(companies)["is_major_studio"] for companies in frame["companies"]])
    return {
        "n_raw_movies": int(funnel[0]["n"]),
        "n_model": int(len(frame)),
        "year_min": int(frame["release_year"].min()),
        "year_max": int(frame["release_year"].max()),
        "hit_rate": float(frame["is_hit"].mean()),
        "franchise_rate": float((frame["is_franchise"] > 0).mean()),
        "major_rate": float(major.mean()),
        "cpi_target_year": CPI_TARGET_YEAR,
        "funnel": funnel,
        "n_train": int(len(train)),
        "n_test": int(len(test)),
    }


def build_suite() -> dict:
    seed_everything()
    started = time.perf_counter()
    movies, credits = ensure_raw_data()
    frame, funnel = load_movies_and_credits(movies, credits)
    print(f"Cleaned modeling table: {len(frame)} films")
    frame = compute_career_features(frame)
    frame = compute_franchise_features(frame)
    print(
        f"Franchise rate {frame['is_franchise'].mean():.3f}; "
        f"median cast prior count {frame['cast_prior_film_count'].median():.2f}"
    )
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    train, test, cutoff = time_split(frame)
    print(f"Time split: train {len(train)} before {cutoff.date()}, test {len(test)}")

    print("Fitting test-set models...")
    evaluation = evaluate_test_suite(train, test)
    print("Cross-validating inside the training period...")
    cv_summary = cross_validate(
        evaluation["train"], evaluation["y_reg_train"], evaluation["y_clf_train"]
    )
    for row in evaluation["rows"]:
        stats = cv_summary.get((row["feature_set"], row["model"], row["task"]), {})
        row["cv_mean"] = stats.get("mean")
        row["cv_std"] = stats.get("std")
        row["cv_folds"] = stats.get("n_folds")

    columns = columns_for("combined", list(evaluation["x_train"].columns))
    regressor = evaluation["fitted"][("combined", "reg")]
    print("SHAP on the combined regressor...")
    values, expected = tree_shap(regressor["model"], evaluation["x_test"][columns])
    shap_summary = summarize_shap(values, columns)
    shap_summary["expected_value"] = expected
    print(
        "SHAP shares "
        + ", ".join(f"{name} {share:.3f}" for name, share in shap_summary["three_way"].items())
    )

    brand = brand_premium(evaluation, values, expected)
    print("Walk-forward era models...")
    eras = temporal_shares(frame)
    misses = miss_table(evaluation)
    films = hypotheticals(evaluation)
    for film in films:
        print(f"  {film['name']}: {film['revenue'] / 1e6:.1f}M, hit {film['hit_probability']:.1%}")

    predictions = evaluation["predictions"].copy()
    print("Paired bootstrap of feature-set differences...")
    paired = paired_bootstrap(
        evaluation["y_reg_test"],
        evaluation["y_clf_test"],
        predictions,
        [("extrinsic", "intrinsic"), ("combined", "extrinsic"), ("combined", "intrinsic"), ("extrinsic", "budget_only")],
    )
    for key, stats in paired.items():
        print(
            f"  {key}: dR2 {stats['d_r2']:+.3f} [{stats['d_r2_ci'][0]:+.3f}, {stats['d_r2_ci'][1]:+.3f}] "
            f"p={stats['p_r2']:.3f}; dAUC {stats['d_auc']:+.3f} p={stats['p_auc']:.3f}"
        )
    predictions["predicted_revenue_combined"] = brand["predicted_dollars"]
    predictions["extrinsic_median_gap"] = brand["median_gap"]
    predictions["brand_premium_budget_held"] = brand["brand_gap"]
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    export_columns = [
        "id",
        "title",
        "release_year",
        "budget_real",
        "revenue_real",
        "is_hit",
        "y_log",
        "predicted_revenue_combined",
        "extrinsic_median_gap",
        "brand_premium_budget_held",
    ]
    export_columns += [column for column in predictions.columns if column.startswith("pred_")]
    predictions.to_csv(REPORTS_DIR / "predictions_test.csv", index=False, columns=export_columns)

    sample = _sample_block(frame, funnel, train, test, cutoff)
    suite = {
        "generated_at": stamp(),
        "python": platform.python_version(),
        "versions": _versions(),
        "sample": {key: value for key, value in sample.items() if key not in {"n_train", "n_test"}},
        "split": {
            "cutoff": str(pd.Timestamp(cutoff).date()),
            "n_train": sample["n_train"],
            "n_test": sample["n_test"],
            "train_year_min": int(train["release_year"].min()),
            "train_year_max": int(train["release_year"].max()),
            "test_year_min": int(test["release_year"].min()),
            "test_year_max": int(test["release_year"].max()),
        },
        "distribution": _distribution(frame),
        "metrics": evaluation["rows"],
        "null_regression": evaluation["null_regression"],
        "null_classification": evaluation["null_classification"],
        "roc": evaluation["roc"],
        "shap": shap_summary,
        "brand": brand,
        "temporal": eras,
        "misses": misses,
        "miss_scatter": _miss_scatter(predictions, misses),
        "hypothetical": films,
        "paired": paired,
    }
    artifact = {
        "builder": evaluation["builder"],
        "regressor": regressor,
        "classifier": evaluation["fitted"][("combined", "clf")],
        "reg_columns": columns,
        "clf_columns": columns,
        "target_year": CPI_TARGET_YEAR,
        "genres": list(frame["genres"].explode().dropna().unique()),
        "generated_at": suite["generated_at"],
    }
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, MODELS_DIR / "poster_model.joblib")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(suite, CACHE_PATH)
    print(f"Pipeline core finished in {time.perf_counter() - started:.0f}s")
    return suite


def publish(suite: dict) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    write_figures(suite)
    write_results(suite)
    write_metrics_json(suite)
    write_poster_outline(suite)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Fit the movie-success poster pipeline.")
    parser.add_argument(
        "--from-cache",
        action="store_true",
        help="Rewrite figures and reports from reports/.cache/suite.joblib without refitting.",
    )
    args = parser.parse_args(argv)
    if args.from_cache:
        suite = joblib.load(CACHE_PATH)
    else:
        suite = build_suite()
    publish(suite)
    counts = json.loads((REPORTS_DIR / "metrics.json").read_text())["poster_word_counts"]
    print("Poster draft word counts:", counts)


if __name__ == "__main__":
    main()
