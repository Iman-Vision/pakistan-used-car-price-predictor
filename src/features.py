"""Feature engineering as a scikit-learn transformer so it runs at train and predict time."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from . import config

ENGINE_BINS = [0, 800, 1000, 1300, 1600, 2000, 3000, 8000]
ENGINE_LABELS = ["<=800", "801-1000", "1001-1300", "1301-1600", "1601-2000", "2001-3000", ">3000"]

NUMERIC_FEATURES = [
    "car_age",
    "year",
    "mileage_km",
    "km_per_year",
    "engine_cc",
    "is_automatic",
    "is_4wd",
]
CATEGORICAL_FEATURES = ["brand", "model", "engine_band", "fuel_type", "city"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

FOUR_WD_PATTERN = r"4x4|4wd|awd|4 wd|all wheel"


class CarFeatureEngineer(BaseEstimator, TransformerMixin):
    """Turn the cleaned listing columns into model-ready features.

    Rare brands, models and cities are grouped into "Other" using frequencies
    learned on the training data only, so no information leaks from the test set.
    """

    def __init__(
        self,
        reference_year: int = config.REFERENCE_YEAR,
        top_n_brands: int = config.TOP_N_BRANDS,
        top_n_models: int = config.TOP_N_MODELS,
        min_city_freq: int = config.MIN_CITY_FREQ,
    ):
        self.reference_year = reference_year
        self.top_n_brands = top_n_brands
        self.top_n_models = top_n_models
        self.min_city_freq = min_city_freq

    def fit(self, X: pd.DataFrame, y=None) -> "CarFeatureEngineer":
        brands = X["brand"].astype("string").fillna("Unknown")
        models = X["model"].astype("string").fillna("Unknown")
        cities = X["city"].astype("string").fillna("Unknown")

        self.known_brands_ = set(brands.value_counts().head(self.top_n_brands).index)
        self.known_models_ = set(models.value_counts().head(self.top_n_models).index)
        city_counts = cities.value_counts()
        self.known_cities_ = set(city_counts[city_counts >= self.min_city_freq].index)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        year = pd.to_numeric(df["year"], errors="coerce")
        mileage = pd.to_numeric(df["mileage_km"], errors="coerce")
        engine = pd.to_numeric(df["engine_cc"], errors="coerce")

        car_age = (self.reference_year - year).clip(lower=0)
        km_per_year = mileage / car_age.clip(lower=1)

        brand = df["brand"].astype("string").fillna("Unknown")
        model = df["model"].astype("string").fillna("Unknown")
        city = df["city"].astype("string").fillna("Unknown")

        variant = df["variant"].astype("string").fillna("") if "variant" in df else pd.Series("", index=df.index)

        out = pd.DataFrame(index=df.index)
        out["year"] = year
        out["car_age"] = car_age
        out["mileage_km"] = mileage
        out["km_per_year"] = km_per_year
        out["engine_cc"] = engine
        out["is_automatic"] = (df["transmission"].astype("string") == "Automatic").astype(int)
        out["is_4wd"] = variant.str.contains(FOUR_WD_PATTERN, case=False, regex=True, na=False).astype(int)
        out["brand"] = brand.where(brand.isin(self.known_brands_), "Other")
        out["model"] = model.where(model.isin(self.known_models_), "Other")
        out["engine_band"] = pd.cut(engine, bins=ENGINE_BINS, labels=ENGINE_LABELS, include_lowest=True).astype("string")
        out["fuel_type"] = df["fuel_type"].astype("string").fillna("Unknown")
        out["city"] = city.where(city.isin(self.known_cities_), "Other")

        for col in CATEGORICAL_FEATURES:
            values = out[col].astype("object")
            out[col] = values.where(values.notna(), np.nan)
        return out
