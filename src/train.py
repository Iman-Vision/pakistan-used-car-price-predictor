"""Trains, compares, tunes and saves the used-car price models.

Run as a script with:  python -m src.train
The notebook imports the same functions so the story and the logic stay in sync.
"""
from __future__ import annotations

import json
import platform
import time

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pickle
import seaborn as sns
import sklearn
import xgboost
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (
    KFold,
    RandomizedSearchCV,
    cross_validate,
    train_test_split,
)

from . import config, data
from .pipeline import RAW_INPUT_COLUMNS, build_pipeline, get_models

sns.set_theme(style="whitegrid", palette="deep")

MODEL_NOTES = {
    "Decision Tree": (
        "Easy to read and fast; handles non-linear splits and needs no scaling.",
        "Overfits easily, high variance, and predicts in steps rather than a smooth price.",
    ),
    "Random Forest": (
        "Strong accuracy, robust to noise and outliers, gives usable feature importance.",
        "Slower and larger to store; less interpretable than a single tree.",
    ),
    "Gradient Boosting": (
        "Usually the best accuracy on tabular data; learns slowly and carefully.",
        "More hyperparameters to tune and slower to train than a single tree.",
    ),
    "XGBoost": (
        "Top accuracy with regularisation, early stopping and missing-value handling.",
        "Many hyperparameters, longer tuning, and a heavier dependency.",
    ),
    "SVR": (
        "Works well on smooth, scaled features and is robust to outliers with the right C.",
        "Slow on large data and very sensitive to feature scaling and its parameters.",
    ),
    "Ridge (baseline)": (
        "Simple, fast and stable reference that proves the complex models add value.",
        "Only captures linear effects; misses the interactions that drive car prices.",
    ),
}


def load_clean_split(seed: int = config.RANDOM_STATE):
    """Load, clean and split the listings into train and test sets."""
    raw = data.load_raw()
    clean, stats = data.clean(raw)
    X = clean[RAW_INPUT_COLUMNS].reset_index(drop=True)
    y = clean[config.TARGET].reset_index(drop=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=seed
    )
    return clean, stats, X_train, X_test, y_train, y_test


def regression_metrics(y_true, y_pred) -> dict:
    """MAE, MSE, RMSE, R2 and percentage errors, all in PKR where relevant."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ape = np.abs((y_true - y_pred) / y_true) * 100
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "MSE": mean_squared_error(y_true, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": r2_score(y_true, y_pred),
        "MAPE": float(ape.mean()),
        "MedianAPE": float(np.median(ape)),
    }


def fit_and_evaluate(models: dict, X_train, y_train, X_test, y_test):
    """Fit each model on the training set, time it, and score it on the test set."""
    rows, fitted, predictions = [], {}, {}
    for name, model in models.items():
        start = time.perf_counter()
        model.fit(X_train, y_train)
        train_time = time.perf_counter() - start
        preds = model.predict(X_test)
        metrics = regression_metrics(y_test, preds)
        rows.append({"Model": name, "Training Time (s)": round(train_time, 2), **metrics})
        fitted[name] = model
        predictions[name] = preds
    return pd.DataFrame(rows), fitted, predictions


def cross_validate_models(models: dict, X_train, y_train, folds: int = config.CV_FOLDS) -> pd.DataFrame:
    """5-fold cross-validated MAE and R2 on the training set for every model."""
    cv = KFold(n_splits=folds, shuffle=True, random_state=config.RANDOM_STATE)
    rows = []
    for name, model in models.items():
        scores = cross_validate(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring=("neg_mean_absolute_error", "r2"),
            n_jobs=1,
        )
        mae = -scores["test_neg_mean_absolute_error"]
        r2 = scores["test_r2"]
        rows.append(
            {
                "Model": name,
                "CV MAE mean": mae.mean(),
                "CV MAE std": mae.std(),
                "CV R2 mean": r2.mean(),
                "CV R2 std": r2.std(),
            }
        )
    return pd.DataFrame(rows)


def build_comparison_table(test_df: pd.DataFrame, cv_df: pd.DataFrame) -> pd.DataFrame:
    """Merge test metrics, CV scores and the hand-written notes into one table."""
    table = test_df.merge(cv_df, on="Model")
    table["CV MAE"] = table["CV MAE mean"]
    table["Advantages"] = table["Model"].map(lambda m: MODEL_NOTES[m][0])
    table["Limitations"] = table["Model"].map(lambda m: MODEL_NOTES[m][1])
    return table[
        [
            "Model",
            "Training Time (s)",
            "MAE",
            "RMSE",
            "R2",
            "CV MAE",
            "CV MAE std",
            "Advantages",
            "Limitations",
        ]
    ]


def _prefixed(grid: dict) -> dict:
    return {f"regressor__model__{k}": v for k, v in grid.items()}


RF_GRID = {
    "n_estimators": [200, 300, 400, 600],
    "max_depth": [None, 12, 16, 20, 30],
    "min_samples_leaf": [1, 2, 3, 5],
    "min_samples_split": [2, 5, 10],
    "max_features": [1.0, "sqrt", 0.5, 0.3],
}
XGB_GRID = {
    "n_estimators": [300, 500, 800, 1000],
    "learning_rate": [0.03, 0.05, 0.1, 0.2],
    "max_depth": [3, 4, 6, 8],
    "subsample": [0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
    "min_child_weight": [1, 3, 5],
    "reg_lambda": [1, 2, 5],
}
GB_GRID = {
    "n_estimators": [200, 400, 600, 800],
    "learning_rate": [0.03, 0.05, 0.1, 0.2],
    "max_depth": [3, 4, 5, 6, 7],
    "subsample": [0.7, 0.8, 0.9, 1.0],
}
GRIDS = {"Random Forest": RF_GRID, "XGBoost": XGB_GRID, "Gradient Boosting": GB_GRID}


def tune_model(name: str, base_model, X_train, y_train, n_iter: int = 20, folds: int = config.CV_FOLDS):
    """Randomized search on the named model using 5-fold CV and negative MAE."""
    cv = KFold(n_splits=folds, shuffle=True, random_state=config.RANDOM_STATE)
    search = RandomizedSearchCV(
        base_model,
        param_distributions=_prefixed(GRIDS[name]),
        n_iter=n_iter,
        cv=cv,
        scoring="neg_mean_absolute_error",
        random_state=config.RANDOM_STATE,
        n_jobs=1,
    )
    search.fit(X_train, y_train)
    return search


def transformed_feature_names(pipeline) -> list[str]:
    """Names of the columns that actually reach the final estimator."""
    pipe = pipeline.regressor_ if hasattr(pipeline, "regressor_") else pipeline
    names = np.asarray(pipe.named_steps["prep"].get_feature_names_out())
    mask = pipe.named_steps["variance"].get_support()
    names = names[mask]
    if "select" in pipe.named_steps:
        names = names[pipe.named_steps["select"].get_support()]
    return list(names)


def builtin_importance(model) -> pd.Series:
    """Importance taken from the fitted tree ensemble, aligned to feature names."""
    pipe = model.regressor_ if hasattr(model, "regressor_") else model
    importances = pipe.named_steps["model"].feature_importances_
    return pd.Series(importances, index=transformed_feature_names(model)).sort_values(ascending=False)


def permutation_scores(model, X_test, y_test, n_repeats: int = 5) -> pd.Series:
    """Permutation importance on the raw input columns, measured as MAE increase."""
    result = permutation_importance(
        model, X_test, y_test, n_repeats=n_repeats, random_state=config.RANDOM_STATE,
        scoring="neg_mean_absolute_error",
    )
    return pd.Series(result.importances_mean, index=X_test.columns).sort_values(ascending=False)


def error_analysis(model, X_test, y_test) -> dict:
    """Largest errors, error by price band and error by brand."""
    preds = model.predict(X_test)
    frame = pd.DataFrame(
        {
            "actual": np.asarray(y_test),
            "predicted": preds,
            "error": preds - np.asarray(y_test),
        },
        index=X_test.index,
    )
    frame["abs_error"] = frame["error"].abs()
    frame["pct_error"] = frame["abs_error"] / frame["actual"] * 100
    frame = frame.join(X_test[["brand", "model", "year"]])

    largest = frame.sort_values("abs_error", ascending=False).head(10)
    bands = pd.cut(
        frame["actual"],
        bins=[0, 2e6, 4e6, 6e6, 1e7, np.inf],
        labels=["<2M", "2-4M", "4-6M", "6-10M", ">10M"],
    )
    by_band = frame.groupby(bands, observed=True).agg(
        cars=("actual", "size"), MAE=("abs_error", "mean"), MedianAPE=("pct_error", "median")
    )
    by_brand = (
        frame.groupby("brand")
        .agg(cars=("actual", "size"), MAE=("abs_error", "mean"), MedianAPE=("pct_error", "median"))
        .sort_values("MAE", ascending=False)
    )
    return {"frame": frame, "largest": largest, "by_band": by_band, "by_brand": by_brand}


def build_quantile_models(X_train, y_train):
    """Two Gradient Boosting models for a low and a high price estimate."""
    lower = build_pipeline(
        GradientBoostingRegressor(loss="quantile", alpha=0.1, n_estimators=400, learning_rate=0.05, max_depth=4, random_state=config.RANDOM_STATE)
    )
    upper = build_pipeline(
        GradientBoostingRegressor(loss="quantile", alpha=0.9, n_estimators=400, learning_rate=0.05, max_depth=4, random_state=config.RANDOM_STATE)
    )
    lower.fit(X_train, y_train)
    upper.fit(X_train, y_train)
    return lower, upper


def save_artifacts(model, metadata: dict) -> None:
    """Save the fitted pipeline as Joblib and Pickle plus the metadata JSON."""
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, config.MODELS_DIR / "best_model.joblib")
    with open(config.MODELS_DIR / "best_model.pkl", "wb") as handle:
        pickle.dump(model, handle)
    with open(config.MODELS_DIR / "model_metadata.json", "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)


def build_metadata(model, X_train, X_test, clean, test_metrics: dict, cv_metrics: dict) -> dict:
    """Everything the app needs: metrics, feature names, category lists and versions."""
    engineer = model.regressor_.named_steps["engineer"] if hasattr(model, "regressor_") else model.named_steps["engineer"]
    return {
        "project": "AutoWorth PK",
        "target": config.TARGET,
        "reference_year": config.REFERENCE_YEAR,
        "training_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "test_metrics": {k: float(v) for k, v in test_metrics.items()},
        "cv_metrics": {k: float(v) for k, v in cv_metrics.items()},
        "input_features": RAW_INPUT_COLUMNS,
        "categories": {
            "brand": sorted(engineer.known_brands_ | {"Other"}),
            "model": sorted(engineer.known_models_ | {"Other"}),
            "city": sorted(engineer.known_cities_ | {"Other"}),
            "fuel_type": sorted(clean["fuel_type"].dropna().unique().tolist()),
            "transmission": ["Automatic", "Manual"],
            "engine_band": ["<=800", "801-1000", "1001-1300", "1301-1600", "1601-2000", "2001-3000", ">3000"],
        },
        "numeric_ranges": {
            "year": [int(clean["year"].min()), int(clean["year"].max())],
            "mileage_km": [int(clean["mileage_km"].min()), int(clean["mileage_km"].quantile(0.99))],
            "engine_cc": [int(clean["engine_cc"].min()), int(clean["engine_cc"].max())],
        },
        "versions": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
    }


def save_charts(clean, comparison: pd.DataFrame, y_test, best_pred, importance) -> None:
    """Save the key charts as PNG files in the images folder."""
    config.IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    y_test = np.asarray(y_test)
    best_pred = np.asarray(best_pred)

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.histplot(clean[config.TARGET] / 1e5, bins=60, ax=ax, color="#1f77b4")
    ax.set_title("Used-car asking price distribution")
    ax.set_xlabel("Price (hundred thousand PKR)")
    ax.set_ylabel("Listings")
    fig.tight_layout()
    fig.savefig(config.IMAGES_DIR / "01_price_distribution.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=comparison.sort_values("MAE"), x="MAE", y="Model", ax=ax, color="#2ca02c")
    ax.set_title("Test MAE by model")
    ax.set_xlabel("MAE (PKR)")
    fig.tight_layout()
    fig.savefig(config.IMAGES_DIR / "02_model_mae.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    order = comparison.sort_values("Training Time (s)")
    sns.barplot(data=order, x="Training Time (s)", y="Model", ax=ax, color="#ff7f0e")
    ax.set_title("Training time by model")
    fig.tight_layout()
    fig.savefig(config.IMAGES_DIR / "03_training_time.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.scatter(y_test / 1e5, best_pred / 1e5, s=8, alpha=0.4, color="#1f77b4")
    lim = max(y_test.max(), best_pred.max()) / 1e5
    ax.plot([0, lim], [0, lim], color="black", linewidth=1)
    ax.set_title("Predicted vs actual price (best model)")
    ax.set_xlabel("Actual (hundred thousand PKR)")
    ax.set_ylabel("Predicted (hundred thousand PKR)")
    fig.tight_layout()
    fig.savefig(config.IMAGES_DIR / "04_pred_vs_actual.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    residuals = (best_pred - np.asarray(y_test)) / 1e5
    ax.scatter(best_pred / 1e5, residuals, s=8, alpha=0.4, color="#d62728")
    ax.axhline(0, color="black", linewidth=1)
    ax.set_title("Residuals vs predicted price (best model)")
    ax.set_xlabel("Predicted (hundred thousand PKR)")
    ax.set_ylabel("Residual (hundred thousand PKR)")
    fig.tight_layout()
    fig.savefig(config.IMAGES_DIR / "05_residuals.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    top = importance.head(10).sort_values()
    top.plot(kind="barh", ax=ax, color="#9467bd")
    ax.set_title("Top permutation importances (MAE increase)")
    fig.tight_layout()
    fig.savefig(config.IMAGES_DIR / "06_feature_importance.png", dpi=120)
    plt.close(fig)


def main() -> None:
    clean, stats, X_train, X_test, y_train, y_test = load_clean_split()
    data.save_processed(clean)
    print("cleaning:", json.dumps(stats))

    models = get_models()
    test_df, fitted, predictions = fit_and_evaluate(models, X_train, y_train, X_test, y_test)
    cv_df = cross_validate_models(models, X_train, y_train)
    comparison = build_comparison_table(test_df, cv_df)
    print(comparison[["Model", "Training Time (s)", "MAE", "RMSE", "R2", "CV MAE", "CV MAE std"]].to_string(index=False))

    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(config.REPORTS_DIR / "model_comparison.csv", index=False)

    ranked = comparison.sort_values("CV MAE")
    print("\nbest by CV MAE:", ranked.iloc[0]["Model"])
    print("\nfull pipeline ready. Artifacts produced by the notebook.")


if __name__ == "__main__":
    main()
