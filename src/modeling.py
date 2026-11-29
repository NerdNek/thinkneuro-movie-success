"""Linear and gradient-boosted models with a time-ordered protocol.

Hyperparameters for each fit are chosen on the latest 15% of that fit's
training rows, then the model is refit on all of those rows. Test labels are
not used for fitting, early stopping, regularization, or the classification
threshold. Cross-validation is an expanding time split on the training period.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor, early_stopping, log_evaluation
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score, mean_squared_error, r2_score, roc_auc_score, roc_curve
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

from src.config import CV_SPLITS, FEATURE_SET_ORDER, N_BOOTSTRAP, SEED
from src.features import FeatureBuilder, columns_for

ALPHAS = np.logspace(-2, 3, 8)
CS = np.logspace(-2, 2, 7)


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def medape_from_log(y_log: np.ndarray, pred_log: np.ndarray) -> float:
    actual = np.exp(y_log)
    predicted = np.exp(pred_log)
    return float(np.median(np.abs(predicted - actual) / np.maximum(actual, 1.0)))


def _cut(n_rows: int, fraction: float = 0.85) -> int | None:
    cut = int(n_rows * fraction)
    if cut < 80 or n_rows - cut < 40:
        return None
    return cut


def _lgbm(task: str, n_estimators: int):
    common = dict(
        n_estimators=int(n_estimators),
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=25,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=SEED,
        n_jobs=1,
        verbosity=-1,
        deterministic=True,
        force_row_wise=True,
    )
    if task == "reg":
        return LGBMRegressor(**common)
    return LGBMClassifier(**common)


def _fit_lgbm(X: pd.DataFrame, y: np.ndarray, task: str):
    cut = _cut(len(X))
    n_estimators = 200
    threshold = 0.5
    if cut is not None:
        probe = _lgbm(task, 400)
        probe.fit(
            X.iloc[:cut],
            y[:cut],
            eval_X=X.iloc[cut:],
            eval_y=y[cut:],
            callbacks=[early_stopping(40, verbose=False), log_evaluation(period=0)],
        )
        best = int(getattr(probe, "best_iteration_", 0) or 0)
        n_estimators = max(best, 40)
        if task == "clf":
            tail_prob = probe.predict_proba(X.iloc[cut:])[:, 1]
            threshold = _best_f1_threshold(y[cut:], tail_prob)
    model = _lgbm(task, n_estimators)
    model.fit(X, y)
    return {"kind": "lightgbm", "model": model, "threshold": float(threshold), "n_estimators": n_estimators}


def _fit_linear(X: pd.DataFrame, y: np.ndarray, task: str):
    cut = _cut(len(X))
    if task == "reg":
        chosen = 10.0
        if cut is not None:
            scaler = StandardScaler().fit(X.iloc[:cut])
            train_x = scaler.transform(X.iloc[:cut])
            valid_x = scaler.transform(X.iloc[cut:])
            best_score = -np.inf
            for alpha in ALPHAS:
                model = Ridge(alpha=float(alpha), random_state=SEED)
                model.fit(train_x, y[:cut])
                score = r2_score(y[cut:], model.predict(valid_x))
                if score > best_score:
                    best_score = score
                    chosen = float(alpha)
        scaler = StandardScaler().fit(X)
        model = Ridge(alpha=chosen, random_state=SEED)
        model.fit(scaler.transform(X), y)
        return {"kind": "ridge", "model": model, "scaler": scaler, "alpha": chosen, "threshold": 0.5}
    chosen_c = 1.0
    threshold = 0.5
    if cut is not None:
        scaler = StandardScaler().fit(X.iloc[:cut])
        train_x = scaler.transform(X.iloc[:cut])
        valid_x = scaler.transform(X.iloc[cut:])
        best_score = -np.inf
        best_prob = None
        for c_value in CS:
            model = LogisticRegression(C=float(c_value), max_iter=2000, random_state=SEED)
            model.fit(train_x, y[:cut])
            prob = model.predict_proba(valid_x)[:, 1]
            if len(np.unique(y[cut:])) < 2:
                continue
            score = roc_auc_score(y[cut:], prob)
            if score > best_score:
                best_score = score
                chosen_c = float(c_value)
                best_prob = prob
        if best_prob is not None:
            threshold = _best_f1_threshold(y[cut:], best_prob)
    scaler = StandardScaler().fit(X)
    model = LogisticRegression(C=chosen_c, max_iter=2000, random_state=SEED)
    model.fit(scaler.transform(X), y)
    return {
        "kind": "logistic",
        "model": model,
        "scaler": scaler,
        "C": chosen_c,
        "threshold": float(threshold),
    }


def fit_model(X: pd.DataFrame, y: np.ndarray, task: str, kind: str):
    if kind == "lightgbm":
        return _fit_lgbm(X, y, task)
    if kind == "linear":
        return _fit_linear(X, y, task)
    raise KeyError(kind)


def predict_model(bundle, X: pd.DataFrame, task: str) -> np.ndarray:
    if bundle["kind"] == "lightgbm":
        if task == "reg":
            return bundle["model"].predict(X)
        return bundle["model"].predict_proba(X)[:, 1]
    scaled = bundle["scaler"].transform(X)
    if task == "reg":
        return bundle["model"].predict(scaled)
    return bundle["model"].predict_proba(scaled)[:, 1]


def _best_f1_threshold(y_true: np.ndarray, probability: np.ndarray) -> float:
    best_threshold = 0.5
    best_score = -1.0
    for threshold in np.linspace(0.15, 0.85, 29):
        score = f1_score(y_true, probability >= threshold, zero_division=0)
        if score > best_score:
            best_score = float(score)
            best_threshold = float(threshold)
    return best_threshold


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "rmse": rmse(y_true, y_pred),
        "medape": medape_from_log(y_true, y_pred),
    }


def classification_metrics(y_true: np.ndarray, probability: np.ndarray, threshold: float) -> dict[str, float]:
    metrics = {
        "f1": float(f1_score(y_true, probability >= threshold, zero_division=0)),
        "f1_at_05": float(f1_score(y_true, probability >= 0.5, zero_division=0)),
        "threshold": float(threshold),
    }
    if len(np.unique(y_true)) < 2:
        metrics["auc"] = float("nan")
    else:
        metrics["auc"] = float(roc_auc_score(y_true, probability))
    return metrics


def bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray, fn, n_boot: int = N_BOOTSTRAP, seed: int = SEED):
    rng = np.random.default_rng(seed)
    n_rows = len(y_true)
    stats = []
    for _ in range(n_boot):
        index = rng.integers(0, n_rows, n_rows)
        try:
            value = fn(y_true[index], y_pred[index])
        except ValueError:
            continue
        if value is None or not np.isfinite(value):
            continue
        stats.append(float(value))
    if len(stats) < 200:
        return None, None
    low, high = np.percentile(stats, [2.5, 97.5])
    return float(low), float(high)


def paired_bootstrap(y_reg, y_clf, predictions, pairs, n_boot: int = 2000, seed: int = 0) -> dict:
    """Paired bootstrap of test-set differences in R² and AUC between feature sets.

    The same resampled films score both models, so the interval reflects the
    difference itself. The p-value is two-sided: twice the smaller tail mass at zero.
    """
    y_reg = np.asarray(y_reg, dtype=float)
    y_clf = np.asarray(y_clf, dtype=int)
    rng = np.random.default_rng(seed)
    n_rows = len(y_reg)
    out = {}
    for first, second in pairs:
        reg_a = np.asarray(predictions[f"pred_reg_{first}"], dtype=float)
        reg_b = np.asarray(predictions[f"pred_reg_{second}"], dtype=float)
        clf_a = np.asarray(predictions[f"pred_clf_{first}"], dtype=float)
        clf_b = np.asarray(predictions[f"pred_clf_{second}"], dtype=float)
        d_r2, d_auc = [], []
        for _ in range(n_boot):
            index = rng.integers(0, n_rows, n_rows)
            d_r2.append(r2_score(y_reg[index], reg_a[index]) - r2_score(y_reg[index], reg_b[index]))
            d_auc.append(roc_auc_score(y_clf[index], clf_a[index]) - roc_auc_score(y_clf[index], clf_b[index]))
        d_r2, d_auc = np.array(d_r2), np.array(d_auc)

        def two_sided(draws):
            return float(min(1.0, 2.0 * min((draws <= 0).mean(), (draws >= 0).mean())))

        out[f"{first}-{second}"] = {
            "d_r2": float(r2_score(y_reg, reg_a) - r2_score(y_reg, reg_b)),
            "d_r2_ci": [float(value) for value in np.percentile(d_r2, [2.5, 97.5])],
            "p_r2": two_sided(d_r2),
            "d_auc": float(roc_auc_score(y_clf, clf_a) - roc_auc_score(y_clf, clf_b)),
            "d_auc_ci": [float(value) for value in np.percentile(d_auc, [2.5, 97.5])],
            "p_auc": two_sided(d_auc),
        }
    return out


def _score_pair(task: str, y_true: np.ndarray, y_pred: np.ndarray, threshold: float) -> dict[str, float]:
    if task == "reg":
        return regression_metrics(y_true, y_pred)
    return classification_metrics(y_true, y_pred, threshold)


def cross_validate(train: pd.DataFrame, y_reg: np.ndarray, y_clf: np.ndarray) -> dict:
    """Expanding-window CV. Text models are refit inside each training prefix."""
    # lexsort's last key is the primary key, so this is release date then id.
    sort_key = np.lexsort((train["id"].to_numpy(), pd.to_datetime(train["release_date"]).to_numpy()))
    ordered = train.iloc[sort_key].reset_index(drop=True)
    y_reg_sorted = np.asarray(y_reg)[sort_key]
    y_clf_sorted = np.asarray(y_clf)[sort_key]
    splitter = TimeSeriesSplit(n_splits=CV_SPLITS)
    buckets: dict[tuple[str, str, str], list[float]] = {}
    for fold_number, (train_index, valid_index) in enumerate(splitter.split(ordered), start=1):
        train_index = np.asarray(train_index)
        valid_index = np.asarray(valid_index)
        train_dates = ordered["release_date"].to_numpy()[train_index]
        valid_dates = ordered["release_date"].to_numpy()[valid_index]
        # TimeSeriesSplit cuts on row counts. Several films can share a release
        # date, so the cut can place the same day on both sides. Drop that day
        # from training and keep validation strictly later.
        if len(train_dates) and len(valid_dates) and train_dates.max() >= valid_dates.min():
            boundary = train_dates.max()
            train_index = train_index[train_dates < boundary]
            valid_index = valid_index[valid_dates > boundary]
            train_dates = ordered["release_date"].to_numpy()[train_index]
            valid_dates = ordered["release_date"].to_numpy()[valid_index]
        print(
            f"  CV fold {fold_number}/{CV_SPLITS}: train {len(train_index)}, valid {len(valid_index)}",
            flush=True,
        )
        if len(train_index) < 80 or len(valid_index) < 30:
            print(f"  fold {fold_number} skipped after removing a shared release date", flush=True)
            continue
        fold_train = ordered.iloc[train_index]
        fold_valid = ordered.iloc[valid_index]
        if fold_train["release_date"].max() >= fold_valid["release_date"].min():
            raise RuntimeError("Cross-validation fold is not time ordered")
        builder = FeatureBuilder().fit(fold_train)
        x_train = builder.transform(fold_train, include_post_release=True)
        x_valid = builder.transform(fold_valid, include_post_release=True)
        targets = {
            "reg": (y_reg_sorted[train_index], y_reg_sorted[valid_index]),
            "clf": (y_clf_sorted[train_index], y_clf_sorted[valid_index]),
        }
        for feature_set in FEATURE_SET_ORDER:
            cols = columns_for(feature_set, list(x_train.columns))
            for kind in ("linear", "lightgbm"):
                for task, (y_tr, y_va) in targets.items():
                    bundle = fit_model(x_train[cols], y_tr, task, kind)
                    pred = predict_model(bundle, x_valid[cols], task)
                    scored = _score_pair(task, y_va, pred, bundle["threshold"])
                    key_metric = "r2" if task == "reg" else "auc"
                    buckets.setdefault((feature_set, kind, task), []).append(scored[key_metric])
    summary = {}
    for key, values in buckets.items():
        clean = [value for value in values if np.isfinite(value)]
        summary[key] = {
            "mean": float(np.mean(clean)) if clean else float("nan"),
            "std": float(np.std(clean, ddof=1)) if len(clean) > 1 else float("nan"),
            "n_folds": len(clean),
        }
    return summary


def evaluate_test_suite(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Fit the full training period and score the later test period."""
    train = train.sort_values(["release_date", "id"]).reset_index(drop=True)
    test = test.sort_values(["release_date", "id"]).reset_index(drop=True)
    builder = FeatureBuilder().fit(train)
    x_train = builder.transform(train, include_post_release=True)
    x_test = builder.transform(test, include_post_release=True)
    y_reg_train = np.log(train["revenue_real"].to_numpy(dtype=float))
    y_reg_test = np.log(test["revenue_real"].to_numpy(dtype=float))
    y_clf_train = train["is_hit"].to_numpy(dtype=int)
    y_clf_test = test["is_hit"].to_numpy(dtype=int)

    null_pred = np.full(len(test), float(y_reg_train.mean()))
    null_regression = regression_metrics(y_reg_test, null_pred)
    always_hit = np.ones(len(test))
    null_classification = {
        "auc": 0.5,
        "f1_always_hit": float(f1_score(y_clf_test, always_hit, zero_division=0)),
        "test_hit_rate": float(y_clf_test.mean()),
        "train_hit_rate": float(y_clf_train.mean()),
    }

    rows = []
    predictions = {
        "id": test["id"].to_numpy(),
        "title": test["title"].astype(str).to_numpy(),
        "release_year": test["release_year"].to_numpy(),
        "budget_real": test["budget_real"].to_numpy(dtype=float),
        "revenue_real": test["revenue_real"].to_numpy(dtype=float),
        "is_hit": y_clf_test,
        "y_log": y_reg_test,
    }
    roc_curves = {}
    fitted = {}
    for feature_set in FEATURE_SET_ORDER:
        cols = columns_for(feature_set, list(x_train.columns))
        for kind in ("linear", "lightgbm"):
            for task, y_tr, y_te in (
                ("reg", y_reg_train, y_reg_test),
                ("clf", y_clf_train, y_clf_test),
            ):
                bundle = fit_model(x_train[cols], y_tr, task, kind)
                pred = predict_model(bundle, x_test[cols], task)
                scored = _score_pair(task, y_te, pred, bundle["threshold"])
                if task == "reg":
                    ci = {
                        "r2": bootstrap_ci(y_te, pred, lambda a, b: r2_score(a, b)),
                        "rmse": bootstrap_ci(y_te, pred, rmse),
                    }
                else:
                    threshold = bundle["threshold"]
                    ci = {
                        "auc": bootstrap_ci(
                            y_te,
                            pred,
                            lambda a, b: roc_auc_score(a, b) if len(np.unique(a)) > 1 else np.nan,
                        ),
                        "f1": bootstrap_ci(
                            y_te,
                            pred,
                            lambda a, b, t=threshold: f1_score(a, b >= t, zero_division=0),
                        ),
                    }
                rows.append(
                    {
                        "feature_set": feature_set,
                        "model": kind,
                        "task": task,
                        "metrics": scored,
                        "ci": {name: {"low": bounds[0], "high": bounds[1]} for name, bounds in ci.items()},
                        "n_features": len(cols),
                        "detail": {
                            key: bundle[key]
                            for key in ("threshold", "n_estimators", "alpha", "C")
                            if key in bundle
                        },
                    }
                )
                if kind == "lightgbm":
                    predictions[f"pred_{task}_{feature_set}"] = pred
                    fitted[(feature_set, task)] = bundle
                    if task == "clf" and len(np.unique(y_te)) > 1:
                        fpr, tpr, _ = roc_curve(y_te, pred)
                        roc_curves[feature_set] = {
                            "fpr": fpr.tolist(),
                            "tpr": tpr.tolist(),
                            "auc": scored["auc"],
                        }
    return {
        "builder": builder,
        "x_train": x_train,
        "x_test": x_test,
        "train": train,
        "test": test,
        "y_reg_train": y_reg_train,
        "y_reg_test": y_reg_test,
        "y_clf_train": y_clf_train,
        "y_clf_test": y_clf_test,
        "rows": rows,
        "predictions": pd.DataFrame(predictions),
        "roc": roc_curves,
        "fitted": fitted,
        "null_regression": null_regression,
        "null_classification": null_classification,
    }
