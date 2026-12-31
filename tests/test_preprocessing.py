import pandas as pd

from src.config import MODEL_FEATURES, RAW_DATA_PATH, TARGET_COLUMN
from src.data_preprocessing import (
    build_preprocessor,
    clean_dataset,
    load_raw_dataset,
)


def test_raw_dataset_loads_with_expected_columns():
    dataframe = load_raw_dataset(RAW_DATA_PATH)
    assert isinstance(dataframe, pd.DataFrame)
    assert len(dataframe) > 20000
    for column in ["price", "bedrooms", "bathrooms", "sqft_living", "zipcode", "yr_built"]:
        assert column in dataframe.columns


def test_clean_dataset_handles_missing_and_invalid_values():
    sample = pd.DataFrame(
        [
            {
                "id": 1,
                "date": "20141013T000000",
                "price": 500000.0,
                "bedrooms": 3,
                "bathrooms": 2.0,
                "sqft_living": 1800,
                "sqft_lot": 5000,
                "floors": 1.0,
                "waterfront": 0,
                "view": 0,
                "condition": 3,
                "grade": 7,
                "sqft_above": 1800,
                "sqft_basement": 0,
                "yr_built": 1995,
                "yr_renovated": 0,
                "zipcode": 98103,
                "lat": 47.65,
                "long": -122.34,
                "sqft_living15": 1750,
                "sqft_lot15": 5000,
            }
        ]
        * 120
    )
    sample.loc[0, "bedrooms"] = 0
    sample.loc[1, "bathrooms"] = 0
    sample.loc[2, "bedrooms"] = 33
    sample.loc[3, "sqft_lot"] = None

    cleaned, report = clean_dataset(sample)
    assert cleaned.isna().sum().sum() == 0
    assert (cleaned["bedrooms"] > 0).all()
    assert (cleaned["bedrooms"] <= 15).all()
    assert (cleaned["bathrooms"] > 0).all()
    assert report["invalid_bedrooms_zero_count"] >= 1
    assert report["invalid_bathrooms_zero_count"] >= 1
    assert report["invalid_bedrooms_extreme_count"] >= 1
    assert list(cleaned.columns) == MODEL_FEATURES + ["sqft_above", TARGET_COLUMN]


def test_preprocessor_transforms_without_nans():
    raw_df = load_raw_dataset(RAW_DATA_PATH)
    cleaned_df, _ = clean_dataset(raw_df.head(500))
    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(cleaned_df[MODEL_FEATURES])
    assert transformed.shape[0] == len(cleaned_df)
    assert transformed.shape[1] >= len(MODEL_FEATURES)
