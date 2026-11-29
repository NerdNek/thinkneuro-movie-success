"""Poster figures. One palette, 300 dpi, no dependence on a film having been seen."""

from __future__ import annotations

import numpy as np
from matplotlib import pyplot as plt

from src.config import FEATURE_SET_LABELS, FEATURE_SET_ORDER, FIG_DIR

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
SKY = "#56B4E9"
VERMILLION = "#D55E00"
PURPLE = "#CC79A7"
INK = "#1F1F1F"
GRAY = "#6B6B6B"
LIGHT = "#F2F2F2"

THREE_COLORS = {"Budget": GREEN, "Branding": BLUE, "Intrinsic": ORANGE}
MODEL_COLORS = {"linear": SKY, "lightgbm": BLUE}


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 12,
            "axes.titlesize": 15,
            "axes.titleweight": "regular",
            "axes.labelsize": 12,
            "axes.labelcolor": INK,
            "axes.edgecolor": "#BFBFBF",
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "legend.fontsize": 10,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": "#E4E4E4",
            "grid.linewidth": 0.8,
            "axes.axisbelow": True,
            "figure.dpi": 120,
        }
    )


def _save(fig, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / name, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _pretty(name: str) -> str:
    if name.startswith("plot_svd_"):
        return f"Plot topic {int(name[-2:]) + 1}"
    if name.startswith("kw_svd_"):
        return f"Keyword topic {int(name[-2:]) + 1}"
    if name.startswith("genre_"):
        return "Genre: " + name.replace("genre_", "").replace("_", " ").title()
    if name.startswith("studio_"):
        return "Studio: " + name.replace("studio_", "").replace("_", " ").title()
    if name.startswith("lang_"):
        return "Language: " + name.replace("lang_", "").upper()
    text = name.replace("_", " ")
    return text[:1].upper() + text[1:]


def _metric_row(suite, feature_set, model, task):
    for row in suite["metrics"]:
        if row["feature_set"] == feature_set and row["model"] == model and row["task"] == task:
            return row
    raise KeyError((feature_set, model, task))


def fig_distribution(suite) -> None:
    apply_style()
    dist = suite["distribution"]
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 5.2))
    axes[0].hist(dist["log10_revenue"], bins=28, color=BLUE, edgecolor="white", linewidth=0.4)
    axes[0].axvline(dist["median_log10"], color=VERMILLION, linewidth=1.4, label="Median")
    axes[0].set_xlabel("Real revenue, log10 of 2016 dollars")
    axes[0].set_ylabel("Films")
    axes[0].set_title("Box office in the modeling sample")
    axes[0].legend()

    decades = dist["decades"]
    x = np.arange(len(decades))
    axes[1].bar(x, [item["hit_rate"] for item in decades], color=ORANGE, width=0.72)
    axes[1].set_xticks(x, [item["label"] for item in decades], rotation=0)
    axes[1].set_ylim(0, 1)
    axes[1].set_ylabel("Share with revenue ≥ 2× budget")
    axes[1].set_title("Hit rate by decade")
    for index, item in enumerate(decades):
        axes[1].text(index, item["hit_rate"] + 0.03, f"n={item['n']}", ha="center", va="bottom", fontsize=8, color=GRAY)
    fig.suptitle("What the model is asked to predict", fontsize=16, y=1.02)
    _save(fig, "fig01_distribution.png")


def fig_performance(suite) -> None:
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.6))
    specs = [
        (axes[0], "reg", "r2", "Test R² on log real revenue"),
        (axes[1], "clf", "auc", "Test AUC for a hit (revenue ≥ 2× budget)"),
    ]
    x = np.arange(len(FEATURE_SET_ORDER))
    width = 0.36
    for ax, task, metric, title in specs:
        for offset, model, label in ((-width / 2, "linear", "Linear baseline"), (width / 2, "lightgbm", "LightGBM")):
            heights, lows, highs = [], [], []
            for feature_set in FEATURE_SET_ORDER:
                row = _metric_row(suite, feature_set, model, task)
                value = row["metrics"][metric]
                heights.append(value)
                ci = row["ci"].get(metric) or {}
                if ci.get("low") is None:
                    lows.append(0.0)
                    highs.append(0.0)
                else:
                    lows.append(value - ci["low"])
                    highs.append(ci["high"] - value)
            bars = ax.bar(
                x + offset,
                heights,
                width=width,
                color=MODEL_COLORS[model],
                label=label,
                yerr=np.vstack([lows, highs]),
                capsize=2,
                error_kw={"elinewidth": 0.8, "ecolor": INK},
            )
            for bar, feature_set in zip(bars, FEATURE_SET_ORDER, strict=True):
                if feature_set == "combined_postrelease":
                    bar.set_hatch("//")
                    bar.set_edgecolor("white")
        ax.axhline(0.0 if metric == "r2" else 0.5, color="#B0B0B0", linewidth=0.8, zorder=0)
        ax.set_xticks(x, [FEATURE_SET_LABELS[name].replace(" + ", "\n+") for name in FEATURE_SET_ORDER])
        ax.set_title(title)
        ax.set_ylabel("R²" if metric == "r2" else "AUC")
    axes[0].legend(loc="upper left")
    fig.suptitle("Held-out performance by feature set", fontsize=16, y=1.03)
    fig.text(
        0.01,
        -0.02,
        "Error bars are 95% bootstrap intervals on the time-held-out test. Hatched bars add post-release votes and popularity and are not a fair pre-release model.",
        fontsize=8,
        color=GRAY,
    )
    _save(fig, "fig02_model_comparison.png")


def fig_roc(suite) -> None:
    apply_style()
    fig, ax = plt.subplots(figsize=(7.2, 6.3))
    colors = {
        "budget_only": GRAY,
        "extrinsic": BLUE,
        "intrinsic": ORANGE,
        "combined": GREEN,
        "combined_postrelease": PURPLE,
    }
    ax.plot([0, 1], [0, 1], color="#C8C8C8", linewidth=1)
    for feature_set in FEATURE_SET_ORDER:
        curve = suite["roc"].get(feature_set)
        if not curve:
            continue
        style = "--" if feature_set == "combined_postrelease" else "-"
        ax.plot(
            curve["fpr"],
            curve["tpr"],
            color=colors[feature_set],
            linestyle=style,
            linewidth=2.0,
            label=f"{FEATURE_SET_LABELS[feature_set]}  {curve['auc']:.3f}",
        )
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Ranking hits on films released after the cutoff")
    ax.legend(title="LightGBM AUC", loc="lower right")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal", adjustable="box")
    _save(fig, "fig03_roc.png")


def fig_shap(suite) -> None:
    apply_style()
    top = suite["shap"]["top"][:12][::-1]
    fig, ax = plt.subplots(figsize=(8.6, 6.5))
    colors = []
    for row in top:
        if row["subgroup"] == "Budget":
            colors.append(GREEN)
        elif row["family"] == "extrinsic":
            colors.append(BLUE)
        else:
            colors.append(ORANGE)
    ax.barh([_pretty(row["feature"]) for row in top], [row["mean_abs"] for row in top], color=colors)
    ax.set_xlabel("Mean |SHAP| on log real revenue")
    ax.set_title("What moves the combined model's prediction")
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=GREEN, label="Budget"),
        plt.Rectangle((0, 0), 1, 1, color=BLUE, label="Branding"),
        plt.Rectangle((0, 0), 1, 1, color=ORANGE, label="Intrinsic"),
    ]
    ax.legend(handles=handles, loc="lower right")
    _save(fig, "fig04_shap_importance.png")


def fig_group_share(suite) -> None:
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.5), gridspec_kw={"width_ratios": [1.0, 1.25]})
    three = suite["shap"]["three_way"]
    names = ["Budget", "Branding", "Intrinsic"]
    axes[0].barh(names[::-1], [three[name] for name in names][::-1], color=[THREE_COLORS[name] for name in names][::-1])
    for index, name in enumerate(names[::-1]):
        axes[0].text(three[name] + 0.01, index, f"{100 * three[name]:.1f}%", va="center", fontsize=11)
    axes[0].set_xlim(0, max(three.values()) * 1.25)
    axes[0].set_xlabel("Share of group-level |SHAP|")
    axes[0].set_title("Budget, branding, and content")

    subgroups = sorted(suite["shap"]["subgroup_share"].items(), key=lambda item: item[1])
    sub_colors = []
    for name, _share in subgroups:
        if name == "Budget":
            sub_colors.append(GREEN)
        elif name in {"Cast", "Director", "Studio", "Franchise"}:
            sub_colors.append(BLUE)
        else:
            sub_colors.append(ORANGE)
    axes[1].barh([name for name, _share in subgroups], [share for _name, share in subgroups], color=sub_colors)
    axes[1].set_xlabel("Share of group-level |SHAP|")
    axes[1].set_title("Finer groups")
    fig.suptitle("Where the explanation comes from", fontsize=16, y=1.02)
    _save(fig, "fig05_group_share.png")


def fig_brand(suite) -> None:
    apply_style()
    brand = suite["brand"]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.5))
    labels = ["Observed\nfeatures", "Extrinsic features\nat training median", "Branding removed\nbudget held"]
    values = [
        brand["mean_predicted"] / 1e6,
        brand["mean_at_median_extrinsic"] / 1e6,
        brand["mean_brand_off"] / 1e6,
    ]
    colors = [INK, PURPLE, BLUE]
    axes[0].bar(labels, values, color=colors, width=0.72)
    axes[0].set_ylabel("Mean predicted revenue, millions of 2016 $")
    axes[0].set_title("Counterfactual predictions on the test set")
    gap = brand["brand_gap"] / 1e6
    axes[1].hist(gap, bins=30, color=BLUE, edgecolor="white", linewidth=0.4)
    axes[1].axvline(brand["mean_brand_gap"] / 1e6, color=VERMILLION, linewidth=1.5, label="Mean")
    axes[1].axvline(brand["median_brand_gap"] / 1e6, color=ORANGE, linewidth=1.5, label="Median")
    axes[1].set_xlabel("Predicted $M lost if branding is removed")
    axes[1].set_ylabel("Test films")
    axes[1].set_title("Film-level brand gap, budget held fixed")
    axes[1].legend()
    fig.suptitle("How much predicted revenue the branding features carry", fontsize=16, y=1.02)
    _save(fig, "fig06_brand_premium.png")


def fig_temporal(suite) -> None:
    apply_style()
    eras = [era for era in suite["temporal"] if not era.get("skipped")]
    fig, ax = plt.subplots(figsize=(8.8, 5.6))
    if not eras:
        ax.text(0.5, 0.5, "No era had enough earlier films", ha="center")
        _save(fig, "fig07_temporal_share.png")
        return
    x = np.arange(len(eras))
    width = 0.24
    for offset, name in ((-width, "Budget"), (0.0, "Branding"), (width, "Intrinsic")):
        heights, yerr_low, yerr_high = [], [], []
        for era in eras:
            stat = era["per_film"][name]
            heights.append(stat["mean"])
            yerr_low.append(stat["mean"] - stat["low"])
            yerr_high.append(stat["high"] - stat["mean"])
        ax.bar(
            x + offset,
            heights,
            width=width,
            color=THREE_COLORS[name],
            label=name,
            yerr=np.vstack([yerr_low, yerr_high]),
            capsize=2,
            error_kw={"elinewidth": 0.8, "ecolor": INK},
        )
    labels = [f"{era['era']}\nn={era['n_era']}, R²={era['r2']:.2f}" for era in eras]
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Mean share of each film's |SHAP|")
    ax.set_title("Walk-forward explanation by era")
    ax.legend(loc="upper right")
    fig.text(
        0.01,
        -0.04,
        "Each era is explained by a model trained only on earlier films. Error bars are 95% bootstrap intervals across films in the era.",
        fontsize=8,
        color=GRAY,
    )
    _save(fig, "fig07_temporal_share.png")


def fig_misses(suite) -> None:
    apply_style()
    scatter = suite["miss_scatter"]
    fig, ax = plt.subplots(figsize=(8.8, 7.4))
    actual = np.asarray(scatter["actual"]) / 1e6
    predicted = np.asarray(scatter["predicted"]) / 1e6
    ax.scatter(actual, predicted, s=16, c="#C5C5C5", alpha=0.85, linewidths=0, label="Test films", zorder=1)
    limit = max(actual.max(), predicted.max()) * 1.15
    ax.plot([0.05, limit], [0.05, limit], color=INK, linewidth=1.0, label="Perfect prediction")
    ax.scatter(
        np.asarray(scatter["over_actual"]) / 1e6,
        np.asarray(scatter["over_predicted"]) / 1e6,
        s=36,
        c=VERMILLION,
        label="Over-predicted",
        zorder=2,
    )
    ax.scatter(
        np.asarray(scatter["under_actual"]) / 1e6,
        np.asarray(scatter["under_predicted"]) / 1e6,
        s=36,
        c=BLUE,
        label="Under-predicted",
        zorder=2,
    )
    for title, x_value, y_value in scatter["labels"]:
        ax.annotate(
            title,
            (x_value / 1e6, y_value / 1e6),
            textcoords="offset points",
            xytext=(6, 6),
            fontsize=8,
            color=INK,
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Actual revenue, millions of 2016 $")
    ax.set_ylabel("Predicted revenue, millions of 2016 $")
    ax.set_title("Largest misses on the time-held-out test")
    ax.legend(loc="upper left")
    _save(fig, "fig08_miss_analysis.png")


def fig_hypothetical(suite) -> None:
    apply_style()
    films = suite["hypothetical"]
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 5.4))
    names = [film["name"].replace(" ", "\n") for film in films]
    colors = [ORANGE, BLUE]
    revenues = [film["revenue"] / 1e6 for film in films]
    probabilities = [film["hit_probability"] for film in films]
    axes[0].bar(names, revenues, color=colors, width=0.62)
    axes[0].set_ylabel("Predicted revenue, millions of 2016 $")
    axes[0].set_title("Predicted box office")
    axes[1].bar(names, probabilities, color=colors, width=0.62)
    axes[1].set_ylim(0, 1)
    axes[1].set_ylabel("Predicted probability revenue ≥ 2× budget")
    axes[1].set_title("Predicted hit probability")
    for ax, values, scale in ((axes[0], revenues, True), (axes[1], probabilities, False)):
        for index, value in enumerate(values):
            label = f"${value:.0f}M" if scale else f"{value:.0%}"
            ax.text(index, value * 1.02, label, ha="center", va="bottom", fontsize=11)
    fig.suptitle("Same model, two films that were never released", fontsize=16, y=1.03)
    fig.text(0.01, -0.06, films[0]["blurb"], fontsize=8, color=GRAY)
    fig.text(0.52, -0.06, films[1]["blurb"], fontsize=8, color=GRAY)
    _save(fig, "fig09_hypothetical.png")


def write_figures(suite) -> None:
    fig_distribution(suite)
    fig_performance(suite)
    fig_roc(suite)
    fig_shap(suite)
    fig_group_share(suite)
    fig_brand(suite)
    fig_temporal(suite)
    fig_misses(suite)
    fig_hypothetical(suite)
