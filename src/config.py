"""Central configuration: paths, constants and the random seed."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
IMAGES_DIR = ROOT / "images"

RAW_2026 = DATA_RAW / "used_cars_pk_2026.csv"
RAW_2023 = DATA_RAW / "used_cars_pk_2023.csv"
PROCESSED_2026 = DATA_PROCESSED / "used_cars_pk_2026_processed.csv"

RANDOM_STATE = 42

# The listings were scraped in 2026. A fixed reference year keeps car_age
# reproducible: age = REFERENCE_YEAR - model_year.
REFERENCE_YEAR = 2026

TARGET = "price_pkr"

MIN_YEAR = 1950
MAX_MILEAGE_KM = 1_000_000
MIN_ENGINE_CC = 500
MAX_ENGINE_CC = 8000
MIN_PRICE_PKR = 100_000

TOP_N_BRANDS = 15
TOP_N_MODELS = 30
MIN_CITY_FREQ = 20

TEST_SIZE = 0.2
CV_FOLDS = 5
