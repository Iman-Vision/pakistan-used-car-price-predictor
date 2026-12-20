"""Load the saved model and turn raw car details into a price estimate."""
from __future__ import annotations

import json

import joblib
import pandas as pd

from . import config
from .pipeline import RAW_INPUT_COLUMNS


def load_model(path=None):
    """Load the fitted pipeline saved with Joblib."""
    return joblib.load(path or config.MODELS_DIR / "best_model.joblib")


def load_metadata(path=None) -> dict:
    """Read the metadata written next to the saved model."""
    with open(path or config.MODELS_DIR / "model_metadata.json", encoding="utf-8") as handle:
        return json.load(handle)


def _as_frame(cars) -> pd.DataFrame:
    frame = pd.DataFrame([cars]) if isinstance(cars, dict) else pd.DataFrame(cars)
    missing = [c for c in RAW_INPUT_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"missing input columns: {missing}")
    return frame[RAW_INPUT_COLUMNS]


def predict_price(cars, model=None):
    """Point estimate in PKR for one car (dict) or many cars (list of dicts)."""
    model = model or load_model()
    return model.predict(_as_frame(cars))


def predict_range(cars, model=None) -> tuple:
    """Lower and upper estimate in PKR from the two quantile models, if present."""
    low_path = config.MODELS_DIR / "quantile_low.joblib"
    high_path = config.MODELS_DIR / "quantile_high.joblib"
    if not (low_path.exists() and high_path.exists()):
        return None
    frame = _as_frame(cars)
    low = joblib.load(low_path).predict(frame)
    high = joblib.load(high_path).predict(frame)
    return low, high


def format_pkr(value: float) -> str:
    """Readable PKR text using lakh and crore."""
    value = float(value)
    if value >= 1e7:
        return f"{value / 1e7:.2f} crore PKR"
    if value >= 1e5:
        return f"{value / 1e5:.2f} lakh PKR"
    return f"{value:,.0f} PKR"
