"""Builds the leakage-safe preprocessing + model pipelines and the model zoo."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_selection import SelectFromModel, VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.compose import TransformedTargetRegressor
from xgboost import XGBRegressor

from . import config
from .features import CarFeatureEngineer

RAW_INPUT_COLUMNS = [
    "brand",
    "model",
    "variant",
    "year",
    "mileage_km",
    "fuel_type",
    "transmission",
    "engine_cc",
    "city",
]


class CorrelationDropper(BaseEstimator, TransformerMixin):
    """Drops one of each pair of numeric columns correlated above a threshold."""

    def __init__(self, threshold: float = 0.90):
        self.threshold = threshold

    def fit(self, X: pd.DataFrame, y=None) -> "CorrelationDropper":
        numeric = X.select_dtypes(include=np.number)
        corr = numeric.corr().abs()
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        self.drop_columns_ = [c for c in upper.columns if (upper[c] > self.threshold).any()]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.drop(columns=self.drop_columns_, errors="ignore")


def build_preprocessor() -> ColumnTransformer:
    """Impute and encode the engineered frame; column types are detected by dtype."""
    numeric_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("num", numeric_pipe, make_column_selector(dtype_include=np.number)),
            ("cat", categorical_pipe, make_column_selector(dtype_exclude=np.number)),
        ]
    )


def build_pipeline(model, target_log: bool = True, use_selection: bool = False) -> Pipeline:
    """Assemble the full pipeline: engineering, de-correlation, preprocessing, model."""
    steps = [
        ("engineer", CarFeatureEngineer()),
        ("collinear", CorrelationDropper(threshold=0.90)),
        ("prep", build_preprocessor()),
        ("variance", VarianceThreshold(threshold=0.0)),
    ]
    if use_selection:
        selector = SelectFromModel(
            RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=config.RANDOM_STATE),
            threshold="median",
        )
        steps.append(("select", selector))
    steps.append(("model", model))

    pipeline = Pipeline(steps)
    if target_log:
        pipeline = TransformedTargetRegressor(
            regressor=pipeline,
            func=np.log1p,
            inverse_func=np.expm1,
            check_inverse=False,
        )
    return pipeline


def get_estimators() -> dict:
    """The five required models plus a simple linear baseline, as raw estimators."""
    return {
        "Decision Tree": DecisionTreeRegressor(
            max_depth=16, min_samples_leaf=5, random_state=config.RANDOM_STATE
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, n_jobs=-1, random_state=config.RANDOM_STATE
        ),
        "Gradient Boosting": GradientBoostingRegressor(random_state=config.RANDOM_STATE),
        "XGBoost": XGBRegressor(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            n_jobs=-1,
            random_state=config.RANDOM_STATE,
        ),
        "SVR": SVR(kernel="rbf", C=10.0, epsilon=0.1, cache_size=1000),
        "Ridge (baseline)": Ridge(alpha=1.0),
    }


def get_models() -> dict[str, Pipeline]:
    """Each raw estimator wrapped in the full training pipeline."""
    return {name: build_pipeline(model) for name, model in get_estimators().items()}
