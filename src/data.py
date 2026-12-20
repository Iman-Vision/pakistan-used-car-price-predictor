"""Loading and cleaning of the raw used-car listing data."""
from __future__ import annotations

import pandas as pd

from . import config

DROP_COLUMNS = [
    "listing_id",
    "title",
    "link",
    "scraped_at",
    "price_outlier_flag",
    "mileage_flag",
    "engine_cc_flag",
]

DUPLICATE_KEY = ["brand", "model", "year", "mileage_km", "price_pkr"]
MAX_KM_PER_YEAR = 100_000


def load_raw(path=None) -> pd.DataFrame:
    """Read the raw listings CSV without changing it."""
    return pd.read_csv(path or config.RAW_2026)


def _coerce_numeric(df: pd.DataFrame) -> pd.DataFrame:
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    for col in ("price_pkr", "mileage_km", "engine_cc"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Apply the row-level cleaning rules and return the cleaned frame plus a report.

    Only rows that are duplicated or physically impossible are removed. Expensive
    but genuine listings are kept: the price distribution is handled later with a
    log target instead of by cutting outliers away.
    """
    stats: dict[str, int | float] = {}
    df = df.copy()

    stats["rows_in"] = len(df)
    df = df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns])
    df = _coerce_numeric(df)

    before = len(df)
    df = df.drop_duplicates(subset=DUPLICATE_KEY, keep="first")
    stats["removed_duplicate_cars"] = before - len(df)

    age = (config.REFERENCE_YEAR - df["year"]).clip(lower=1)
    km_per_year = df["mileage_km"] / age

    rules = {
        "price_non_positive": df["price_pkr"] <= 0,
        "price_below_floor": df["price_pkr"] < config.MIN_PRICE_PKR,
        "year_out_of_range": (df["year"] < config.MIN_YEAR)
        | (df["year"] > config.REFERENCE_YEAR),
        "mileage_negative": df["mileage_km"] < 0,
        "mileage_absurd": df["mileage_km"] > config.MAX_MILEAGE_KM,
        "km_per_year_absurd": km_per_year > MAX_KM_PER_YEAR,
        "engine_out_of_range": (df["engine_cc"] < config.MIN_ENGINE_CC)
        | (df["engine_cc"] > config.MAX_ENGINE_CC),
    }

    for name, mask in rules.items():
        stats[f"removed_{name}"] = int(mask.fillna(False).sum())

    keep = ~(
        rules["price_non_positive"].fillna(False)
        | rules["price_below_floor"].fillna(False)
        | rules["year_out_of_range"].fillna(False)
        | rules["mileage_negative"].fillna(False)
        | rules["mileage_absurd"].fillna(False)
        | rules["km_per_year_absurd"].fillna(False)
        | rules["engine_out_of_range"].fillna(False)
    )
    df = df[keep].reset_index(drop=True)

    stats["rows_out"] = len(df)
    stats["missing_after_clean"] = int(df.isna().sum().sum())
    return df, stats


def missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Missing count and share per column, sorted by the missing count."""
    out = pd.DataFrame(
        {
            "missing": df.isna().sum(),
            "percent": (df.isna().mean() * 100).round(2),
            "dtype": df.dtypes.astype(str),
        }
    )
    return out.sort_values("missing", ascending=False)


def save_processed(df: pd.DataFrame, path=None) -> None:
    """Write the cleaned frame to the processed data folder."""
    out = path or config.PROCESSED_2026
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
