# AutoWorth PK

Pakistan Used-Car Price Predictor

**Author:** Iman (GitHub: [Iman-Vision](https://github.com/Iman-Vision))  
**Date:** 20 December 2026

## Problem

AutoWorth PK estimates the asking price of a used car in Pakistan in Pakistani rupees. The project compares several regression models and serves a trained pipeline through a Streamlit application.

## Dataset

The project uses `used_cars_pk_2026.csv`, taken from the Kaggle dataset [Pakistan Used Cars Dataset: Prices & Specs 2026](https://www.kaggle.com/datasets/danishjmeo/pakistan-used-cars-dataset-prices-and-specs-2026) by Danish Javaid Meo. It holds 10,589 raw used-car listings and 17 columns. The listings were collected from publicly visible PakWheels ads on 28 September 2026. The Kaggle license is "Other (specified in description)": the original content belongs to PakWheels and its users, and the dataset is shared for research and educational use only.

Because that license is non-standard, the raw file is not redistributed in this repository. To re-run the notebook, download `used_cars_pk_2026.csv` from the Kaggle page above and place it at `data/raw/used_cars_pk_2026.csv`. The cleaned frame used for modelling is kept at `data/processed/used_cars_pk_2026_processed.csv`.

The data contains the target `price_pkr`, model year, mileage, brand, model, variant, fuel type, transmission, engine capacity and city. The target is measured in PKR. Cleaning removed 34 duplicate or implausible rows, leaving 10,555 rows and 740 missing values across the cleaned frame.

## Workflow

1. Load and inspect the raw CSV.
2. Parse numeric columns and remove duplicate listings or implausible values.
3. Split 8,444 training rows and 2,111 test rows with `random_state=42`.
4. Engineer car age, kilometres per year, engine band and other features inside the pipeline.
5. Fit imputation, scaling and encoding on training data only.
6. Compare six model families using five-fold cross-validation.
7. Tune the strongest candidates and choose the final model using cross-validated MAE.
8. Evaluate the final model on the test set and save the complete pipeline.

A random split is used because no reliable listing-date field is available for time-aware validation.

## Model Comparison

| Model | Training Time (s) | Test MAE (PKR) | Test RMSE (PKR) | Test R² | CV MAE (PKR) |
|---|---:|---:|---:|---:|---:|
| XGBoost | 1.66 | 601685 | 2358409 | 0.8862 | 570535 |
| Random Forest | 1.19 | 602498 | 2365514 | 0.8856 | 574975 |
| SVR | 3.97 | 637439 | 2362983 | 0.8858 | 602377 |
| Decision Tree | 0.12 | 709958 | 2611194 | 0.8605 | 709618 |
| Gradient Boosting | 1.34 | 842383 | 2848275 | 0.8341 | 798268 |
| Ridge (baseline) | 0.06 | 986878 | 3547946 | 0.7425 | 867815 |

XGBoost is the selected model. It has the lowest test MAE and the lowest cross-validated MAE in the generated comparison. Test metrics are: MAE 601685 PKR, RMSE 2358409 PKR and R² 0.8862. MAPE is 11.34 percent and median absolute percentage error is 6.95 percent.

## Main Findings

Permutation importance shows these MAE increases:

| Feature | MAE Increase (PKR) |
|---|---:|
| Engine capacity | 1962121 |
| Model year | 1642776 |
| Transmission | 476475 |
| Model | 469360 |
| Brand | 467229 |
| Mileage | 282738 |
| Fuel type | 178339 |
| City | 27204 |
| Variant | 3248 |

## Saved Artifacts

- `models/best_model.joblib`
- `models/best_model.pkl`
- `models/quantile_low.joblib`
- `models/quantile_high.joblib`
- `models/model_metadata.json`
- `reports/model_comparison.csv`
- `images/01_price_distribution.png` through `images/06_feature_importance.png`

A trust warning applies to Pickle: only load trusted files because deserialising a Pickle file can execute code. Joblib and Pickle artifacts require compatible library versions. Reload verification confirmed that both formats produce identical predictions. The quantile interval covers 77.0 percent of test listings.

## Setup

For the app only:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

For the full notebook workflow, which adds matplotlib, seaborn, Jupyter and pytest:

```bash
pip install -r requirements-dev.txt
python -m ipykernel install --user --name autoworth-pk
```

The raw data is not committed to this repository, so download `used_cars_pk_2026.csv` from the [Kaggle dataset page](https://www.kaggle.com/datasets/danishjmeo/pakistan-used-cars-dataset-prices-and-specs-2026) and save it as `data/raw/used_cars_pk_2026.csv`. The notebook fails on its first cell without that file. The app and the tests do not need it — they use the saved model in `models/`.

Open `notebooks/01_used_car_price_pipeline.ipynb` in VS Code and select the `.venv` kernel.

## Run the App

```bash
streamlit run app/app.py
```

The app requires a browser and the saved model files in `models/`.

## Run Tests

```bash
.venv\Scripts\python.exe -m pytest tests/test_features.py -ra
```

## Deploy

The app is ready for Streamlit Community Cloud. At runtime it needs only the files in
`models/` and the packages in `requirements.txt`; the raw data is not required.

1. Push this repository to GitHub.
2. Open Streamlit Community Cloud and connect the repository.
3. Select `app/app.py` as the main file.
4. In the advanced settings choose Python 3.12 and keep `requirements.txt` for dependencies.
5. Deploy the app.

## Project Structure

```text
app/
data/
images/
models/
notebooks/
reports/
src/
tests/
```

## Limitations

- Listings are asking prices, not confirmed sale prices.
- The dataset represents a particular listing period.
- Condition, accident history and service history are not included.
- Rare models and brands remain difficult to estimate.
- Duplicate listings may not be fully identifiable.
- The random split is not a time-aware validation.

## Future Improvements

- Add time-aware validation.
- Add condition, accident, ownership and service-history features.
- Expand the dataset and update it more frequently.
- Add model monitoring and automated retraining.
- Compare calibrated quantile coverage against observed test coverage.

## App Preview

![Streamlit app preview](images/app_screenshot.png)
