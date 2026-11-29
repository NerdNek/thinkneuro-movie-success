"""Brand-premium counterfactuals, era shifts, misses, and the two poster films."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from src.config import SEED
from src.explain import dollarize, group_masks, summarize_shap, tree_shap
from src.features import FeatureBuilder, branding_columns, columns_for, group_of
from src.modeling import fit_model, predict_model
from src.scenarios import poster_films, score_film

ERAS = [
    ("1980s", 1980, 1989),
    ("1990s", 1990, 1999),
    ("2000s", 2000, 2009),
    ("2010–2016", 2010, 2016),
]


def _shares_with_ci(values: np.ndarray, columns: list[str], n_boot: int = 500) -> dict[str, dict]:
    masks = group_masks(columns)
    totals = sum(np.abs(values[:, mask].sum(axis=1)) for mask in masks.values())
    totals = np.where(totals == 0, np.nan, totals)
    rng = np.random.default_rng(SEED)
    index = np.arange(len(values))
    out = {}
    for name, mask in masks.items():
        share = np.abs(values[:, mask].sum(axis=1)) / totals
        draws = []
        for _ in range(n_boot):
            take = rng.choice(index, size=len(index), replace=True)
            draws.append(float(np.nanmean(share[take])))
        low, high = np.percentile(draws, [2.5, 97.5])
        out[name] = {"mean": float(np.nanmean(share)), "low": float(low), "high": float(high)}
    return out


def brand_premium(evaluation: dict, shap_values: np.ndarray, expected: float) -> dict:
    """Two counterfactuals on the combined pre-release regressor.

    Median-extrinsic sets every extrinsic column, including log budget, to its
    training median. That is the specified brand-premium contrast. It answers
    how the film's whole extrinsic package differs from a typical training film.

    Brand-off keeps the film's own budget and intrinsic features and sets cast,
    director, studio, and franchise features to the debut / non-major /
    non-franchise code (0). That holds spend fixed, which is the contrast that
    speaks to studio branding and actor recognition rather than to budget.
    """
    bundle = evaluation["fitted"][("combined", "reg")]
    columns = columns_for("combined", list(evaluation["x_train"].columns))
    x_train = evaluation["x_train"][columns]
    x_test = evaluation["x_test"][columns].copy()
    extrinsic = [column for column in columns if group_of(column)[0] == "extrinsic"]
    branding = branding_columns(columns)
    medians = x_train[extrinsic].median()

    observed = predict_model(bundle, x_test, "reg")
    at_median = x_test.copy()
    for column in extrinsic:
        at_median[column] = float(medians[column])
    median_pred = predict_model(bundle, at_median, "reg")
    brand_off = x_test.copy()
    for column in branding:
        brand_off[column] = 0.0
    brand_off_pred = predict_model(bundle, brand_off, "reg")

    dollars = np.exp(observed)
    median_dollars = np.exp(median_pred)
    brand_off_dollars = np.exp(brand_off_pred)
    median_gap = dollars - median_dollars
    brand_gap = dollars - brand_off_dollars

    masks = group_masks(columns)
    shap_dollars = {
        name: dollarize(shap_values, expected, mask) for name, mask in masks.items()
    }
    key_medians = {
        column: float(medians[column])
        for column in (
            "log_budget",
            "is_major_studio",
            "n_major_studios",
            "is_franchise",
            "is_sequel_keyword",
            "has_title_link",
            "cast_prior_film_count",
            "cast_prior_mean_log_revenue",
            "cast_experienced_share",
            "director_prior_film_count",
            "director_prior_mean_log_revenue",
            "director_prior_hit_rate",
        )
        if column in medians.index
    }
    return {
        "mean_predicted": float(dollars.mean()),
        "median_predicted": float(np.median(dollars)),
        "mean_at_median_extrinsic": float(median_dollars.mean()),
        "mean_brand_off": float(brand_off_dollars.mean()),
        "mean_median_gap": float(median_gap.mean()),
        "median_median_gap": float(np.median(median_gap)),
        "mean_brand_gap": float(brand_gap.mean()),
        "median_brand_gap": float(np.median(brand_gap)),
        "share_positive_brand_gap": float(np.mean(brand_gap > 0)),
        "share_positive_median_gap": float(np.mean(median_gap > 0)),
        "train_medians": key_medians,
        "median_gap": median_gap,
        "brand_gap": brand_gap,
        "predicted_dollars": dollars,
        "shap_dollar_mean": {name: float(np.mean(values)) for name, values in shap_dollars.items()},
        "shap_dollar_median": {name: float(np.median(values)) for name, values in shap_dollars.items()},
    }


def temporal_shares(frame: pd.DataFrame) -> list[dict]:
    """Refit on strictly earlier films and explain each era with its own model."""
    eras = []
    for label, start, end in ERAS:
        train = frame.loc[frame["release_year"] < start].sort_values(["release_date", "id"])
        era = frame.loc[(frame["release_year"] >= start) & (frame["release_year"] <= end)].sort_values(
            ["release_date", "id"]
        )
        record = {
            "era": label,
            "start": start,
            "end": end,
            "n_train": int(len(train)),
            "n_era": int(len(era)),
            "skipped": False,
        }
        if len(train) < 200 or len(era) < 80:
            record["skipped"] = True
            record["reason"] = "Fewer than 200 earlier films or fewer than 80 films in the era."
            eras.append(record)
            continue
        print(f"  era {label}: train {len(train)}, explain {len(era)}")
        builder = FeatureBuilder().fit(train)
        x_train = builder.transform(train, include_post_release=False)
        x_era = builder.transform(era, include_post_release=False)
        columns = columns_for("combined", list(x_train.columns))
        y_train = np.log(train["revenue_real"].to_numpy(dtype=float))
        y_era = np.log(era["revenue_real"].to_numpy(dtype=float))
        bundle = fit_model(x_train[columns], y_train, "reg", "lightgbm")
        predicted = predict_model(bundle, x_era[columns], "reg")
        values, _expected = tree_shap(bundle["model"], x_era[columns])
        summary = summarize_shap(values, columns)
        record.update(
            {
                "r2": float(r2_score(y_era, predicted)),
                "three_way": summary["three_way"],
                "per_film": _shares_with_ci(values, columns),
            }
        )
        eras.append(record)
    return eras


def miss_table(evaluation: dict, k: int = 8) -> dict:
    frame = evaluation["predictions"].copy()
    frame["predicted_revenue"] = np.exp(frame["pred_reg_combined"])
    frame["log_error"] = np.log(frame["predicted_revenue"]) - frame["y_log"]
    columns = [
        "title",
        "release_year",
        "budget_real",
        "revenue_real",
        "predicted_revenue",
        "log_error",
        "is_hit",
    ]
    over = frame.nlargest(k, "log_error")[columns]
    under = frame.nsmallest(k, "log_error")[columns]

    def records(table: pd.DataFrame) -> list[dict]:
        rows = []
        for row in table.itertuples(index=False):
            rows.append(
                {
                    "title": row.title,
                    "year": int(row.release_year),
                    "budget": float(row.budget_real),
                    "actual": float(row.revenue_real),
                    "predicted": float(row.predicted_revenue),
                    "log_error": float(row.log_error),
                    "is_hit": int(row.is_hit),
                }
            )
        return rows

    return {"over": records(over), "under": records(under)}


def hypotheticals(evaluation: dict) -> list[dict]:
    builder = evaluation["builder"]
    regressor = evaluation["fitted"][("combined", "reg")]
    classifier = evaluation["fitted"][("combined", "clf")]
    columns = columns_for("combined", list(evaluation["x_train"].columns))
    scored = []
    for film in poster_films(builder):
        numbers = score_film(builder, regressor, classifier, columns, columns, film["frame"])
        scored.append(
            {
                "name": film["name"],
                "blurb": film["blurb"],
                "budget": film["budget"],
                "studio": film["studio"],
                "franchise": film["franchise"],
                "star_percentile": film["star_percentile"],
                **numbers,
            }
        )
    return scored
