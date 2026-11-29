"""TreeSHAP attributions for the combined pre-release LightGBM regressor."""

from __future__ import annotations

import numpy as np
import pandas as pd
import shap

from src.features import group_of


def tree_shap(model, frame: pd.DataFrame) -> tuple[np.ndarray, float]:
    """Exact TreeSHAP values in log-revenue units, plus the model's baseline."""
    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(frame)
    if hasattr(values, "values"):
        values = values.values
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[:, :, 0]
    expected = explainer.expected_value
    if isinstance(expected, (list, tuple, np.ndarray)):
        expected = float(np.asarray(expected).reshape(-1)[0])
    else:
        expected = float(expected)
    if values.shape != (len(frame), frame.shape[1]):
        raise RuntimeError(f"Unexpected SHAP shape {values.shape} for X {frame.shape}")
    return values, expected


def summarize_shap(values: np.ndarray, columns: list[str]) -> dict:
    mean_abs = np.abs(values).mean(axis=0)
    total = float(mean_abs.sum())
    if total <= 0:
        total = 1.0
    rows = []
    family_abs = {"extrinsic": 0.0, "intrinsic": 0.0}
    three_abs = {"Budget": 0.0, "Branding": 0.0, "Intrinsic": 0.0}
    subgroup_abs: dict[str, float] = {}
    for index, column in enumerate(columns):
        family, subgroup = group_of(column)
        magnitude = float(mean_abs[index])
        rows.append(
            {
                "feature": column,
                "mean_abs": magnitude,
                "share": magnitude / total,
                "family": family,
                "subgroup": subgroup,
            }
        )
        if family in family_abs:
            family_abs[family] += magnitude
        if family == "intrinsic":
            three_abs["Intrinsic"] += magnitude
        elif subgroup == "Budget":
            three_abs["Budget"] += magnitude
        elif family == "extrinsic":
            three_abs["Branding"] += magnitude
        subgroup_abs[subgroup] = subgroup_abs.get(subgroup, 0.0) + magnitude
    rows.sort(key=lambda item: item["mean_abs"], reverse=True)

    per_film_total = np.abs(values).sum(axis=1)
    per_film_total = np.where(per_film_total == 0, np.nan, per_film_total)
    per_film = {}
    for name, mask in _masks(columns).items():
        share = np.abs(values)[:, mask].sum(axis=1) / per_film_total
        per_film[name] = float(np.nanmean(share))
    return {
        "top": rows,
        "family_share": {key: value / total for key, value in family_abs.items()},
        "three_way": {key: value / total for key, value in three_abs.items()},
        "subgroup_share": {key: value / total for key, value in subgroup_abs.items()},
        "per_film_three_way": per_film,
        "expected_value": None,
    }


def _masks(columns: list[str]) -> dict[str, np.ndarray]:
    budget, branding, intrinsic = [], [], []
    for column in columns:
        family, subgroup = group_of(column)
        budget.append(subgroup == "Budget")
        branding.append(family == "extrinsic" and subgroup != "Budget")
        intrinsic.append(family == "intrinsic")
    return {
        "Budget": np.array(budget),
        "Branding": np.array(branding),
        "Intrinsic": np.array(intrinsic),
    }


def group_masks(columns: list[str]) -> dict[str, np.ndarray]:
    return _masks(columns)


def dollarize(values: np.ndarray, expected: float, mask: np.ndarray) -> np.ndarray:
    """Predicted dollars minus predicted dollars with this group's SHAP removed.

    The gap is a dollar reading of the log-revenue SHAP, not an additive
    decomposition: the exponential means group gaps do not sum to the total.
    """
    full = expected + values.sum(axis=1)
    without = full - values[:, mask].sum(axis=1)
    return np.exp(full) - np.exp(without)
