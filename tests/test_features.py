"""Small tests for the feature transformer and the saved pipeline."""
import pandas as pd
import pytest

from src import config
from src.features import CATEGORICAL_FEATURES, CarFeatureEngineer

SAMPLE = pd.DataFrame(
    {
        "brand": ["Toyota", "Suzuki", "RareBrand"],
        "model": ["Corolla", "Cultus", "Unknown Model"],
        "variant": ["Altis 1.6", None, "4x4"],
        "year": [2018, 2010, None],
        "mileage_km": [80000, None, 120000],
        "fuel_type": ["Petrol", "Petrol", "Diesel"],
        "transmission": ["Automatic", "Manual", "Automatic"],
        "engine_cc": [1600, 1000, None],
        "city": ["Lahore", "Karachi", "Tiny Town"],
    }
)


def test_transformer_returns_expected_columns():
    out = CarFeatureEngineer().fit_transform(SAMPLE)
    for col in ["car_age", "km_per_year", "engine_band", "is_automatic", "is_4wd"]:
        assert col in out.columns
    for col in CATEGORICAL_FEATURES:
        assert col in out.columns


def test_transformer_handles_missing_values():
    out = CarFeatureEngineer().fit_transform(SAMPLE)
    assert out["mileage_km"].isna().sum() == 1
    assert out["engine_cc"].isna().sum() == 1
    assert out["car_age"].isna().sum() == 1


def test_rare_categories_grouped_as_other():
    engineer = CarFeatureEngineer(top_n_brands=2, min_city_freq=2, top_n_models=2)
    out = engineer.fit_transform(SAMPLE)
    assert out.loc[2, "brand"] == "Other"
    assert out.loc[2, "city"] == "Other"


@pytest.mark.skipif(
    not (config.MODELS_DIR / "best_model.joblib").exists(),
    reason="saved model not available",
)
def test_saved_pipeline_predicts_one_value():
    from src.predict import predict_price

    row = SAMPLE.drop(columns=["model"]).copy()
    row["model"] = "Corolla"
    price = predict_price(row.iloc[0].to_dict())
    assert len(price) == 1
    assert price[0] > 0
