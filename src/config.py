from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
VISUALIZATIONS_DIR = PROJECT_ROOT / "assets" / "visualizations"

RAW_DATA_PATH = RAW_DATA_DIR / "kc_house_data.csv"
PROCESSED_DATA_PATH = PROCESSED_DATA_DIR / "cleaned_kc_house_data.csv"
MODEL_PATH = MODELS_DIR / "trained_model.joblib"
METRICS_PATH = MODELS_DIR / "model_metrics.json"
EDA_SUMMARY_PATH = MODELS_DIR / "eda_summary.json"
CLEANING_REPORT_PATH = MODELS_DIR / "cleaning_report.json"

DATASET_URL = (
    "https://raw.githubusercontent.com/Shreyas3108/"
    "house-price-prediction/master/kc_house_data.csv"
)

TARGET_COLUMN = "price"
REFERENCE_YEAR = 2015
RANDOM_STATE = 42
TEST_SIZE = 0.2

NUMERIC_FEATURES = [
    "bedrooms",
    "bathrooms",
    "sqft_living",
    "sqft_lot",
    "floors",
    "waterfront",
    "view",
    "condition",
    "grade",
    "sqft_basement",
    "property_age",
    "is_renovated",
    "has_basement",
    "sqft_living15",
    "sqft_lot15",
    "lat",
    "long",
]

CATEGORICAL_FEATURES = [
    "zipcode",
]

MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

FEATURE_DESCRIPTIONS = {
    "bedrooms": "Number of bedrooms in the property",
    "bathrooms": "Number of bathrooms (0.25 represents a quarter bath)",
    "sqft_living": "Interior living space area in square feet",
    "sqft_lot": "Total land lot area in square feet",
    "floors": "Total number of floors (levels)",
    "waterfront": "Waterfront view indicator (0 = No, 1 = Yes)",
    "view": "Quality index of the property view (0 to 4)",
    "condition": "Overall physical condition rating (1 to 5)",
    "grade": "Construction and design quality grade (1 to 13)",
    "sqft_above": "Living area above ground level in square feet",
    "sqft_basement": "Basement area in square feet",
    "property_age": "Age of the property relative to the 2015 reference year",
    "is_renovated": "Renovation indicator (0 = Not renovated, 1 = Renovated)",
    "has_basement": "Basement indicator (0 = No basement, 1 = Has basement)",
    "sqft_living15": "Average living area of the 15 nearest neighbors (sq ft)",
    "sqft_lot15": "Average lot area of the 15 nearest neighbors (sq ft)",
    "lat": "Latitude coordinate in King County",
    "long": "Longitude coordinate in King County",
    "zipcode": "Five-digit King County ZIP code",
}
