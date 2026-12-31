import json
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CATEGORICAL_FEATURES,
    CLEANING_REPORT_PATH,
    MODEL_FEATURES,
    NUMERIC_FEATURES,
    PROCESSED_DATA_DIR,
    PROCESSED_DATA_PATH,
    RAW_DATA_PATH,
    REFERENCE_YEAR,
    TARGET_COLUMN,
)


def ensure_directories() -> None:
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    CLEANING_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)


def load_raw_dataset(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {path}. "
            "Place kc_house_data.csv in data/raw/ before running preprocessing."
        )
    return pd.read_csv(path)


def engineer_features(dataframe: pd.DataFrame) -> pd.DataFrame:
    data = dataframe.copy()
    if "yr_built" in data.columns:
        data["property_age"] = (REFERENCE_YEAR - data["yr_built"]).clip(lower=0)
    if "yr_renovated" in data.columns:
        data["is_renovated"] = (data["yr_renovated"] > 0).astype(int)
    if "sqft_basement" in data.columns:
        data["has_basement"] = (data["sqft_basement"] > 0).astype(int)
    if "zipcode" in data.columns:
        data["zipcode"] = data["zipcode"].astype(str)
    return data


def clean_dataset(dataframe: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
    raw_rows = int(dataframe.shape[0])
    raw_cols = int(dataframe.shape[1])
    missing_before = {
        col: int(count) for col, count in dataframe.isna().sum().items()
    }
    total_missing_before = int(dataframe.isna().sum().sum())

    data = dataframe.copy()
    duplicate_rows_removed = int(data.duplicated().sum())
    data = data.drop_duplicates()

    numeric_candidates = data.select_dtypes(include="number").columns
    for col in numeric_candidates:
        if data[col].isna().any():
            data[col] = data[col].fillna(data[col].median())

    object_candidates = data.select_dtypes(exclude="number").columns
    for col in object_candidates:
        if data[col].isna().any():
            mode_values = data[col].mode()
            fill_value = mode_values.iloc[0] if not mode_values.empty else "unknown"
            data[col] = data[col].fillna(fill_value)

    invalid_bedrooms_zero = int((data["bedrooms"] <= 0).sum())
    invalid_bathrooms_zero = int((data["bathrooms"] <= 0).sum())
    invalid_bedrooms_extreme = int((data["bedrooms"] > 15).sum())

    invalid_mask = (
        (data["bedrooms"] <= 0)
        | (data["bathrooms"] <= 0)
        | (data["bedrooms"] > 15)
        | (data[TARGET_COLUMN] <= 0)
        | (data["sqft_living"] <= 0)
    )
    invalid_rows_removed = int(invalid_mask.sum())
    data = data.loc[~invalid_mask].copy()

    upper_price_threshold = float(data[TARGET_COLUMN].quantile(0.99))
    outlier_mask = data[TARGET_COLUMN] > upper_price_threshold
    price_outliers_removed = int(outlier_mask.sum())
    data = data.loc[~outlier_mask].copy()

    data = engineer_features(data)

    columns_to_drop = [
        col for col in ["id", "date", "yr_built", "yr_renovated"] if col in data.columns
    ]
    data = data.drop(columns=columns_to_drop)

    ordered_columns = MODEL_FEATURES + ["sqft_above", TARGET_COLUMN]
    data = data[ordered_columns].reset_index(drop=True)

    cleaning_report = {
        "raw_rows": raw_rows,
        "raw_columns": raw_cols,
        "total_missing_values_before": total_missing_before,
        "missing_values_by_column": missing_before,
        "duplicate_rows_removed": duplicate_rows_removed,
        "invalid_bedrooms_zero_count": invalid_bedrooms_zero,
        "invalid_bathrooms_zero_count": invalid_bathrooms_zero,
        "invalid_bedrooms_extreme_count": invalid_bedrooms_extreme,
        "invalid_rows_removed": invalid_rows_removed,
        "price_99th_percentile_threshold": round(upper_price_threshold, 2),
        "price_outliers_removed": price_outliers_removed,
        "cleaned_rows": int(data.shape[0]),
        "cleaned_columns": int(data.shape[1]),
        "total_rows_removed": raw_rows - int(data.shape[0]),
        "total_missing_values_after": int(data.isna().sum().sum()),
    }
    return data, cleaning_report


def build_preprocessor() -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )


def save_processed_dataset(
    dataframe: pd.DataFrame,
    report: Dict,
    output_path: Path = PROCESSED_DATA_PATH,
    report_path: Path = CLEANING_REPORT_PATH,
) -> None:
    ensure_directories()
    dataframe.to_csv(output_path, index=False)
    with report_path.open("w", encoding="utf-8") as report_file:
        json.dump(report, report_file, indent=2)


def load_processed_dataset(path: Path = PROCESSED_DATA_PATH) -> pd.DataFrame:
    if not path.exists():
        raw_df = load_raw_dataset()
        cleaned_df, report = clean_dataset(raw_df)
        save_processed_dataset(cleaned_df, report, output_path=path)
        return cleaned_df
    dataframe = pd.read_csv(path)
    if "zipcode" in dataframe.columns:
        dataframe["zipcode"] = dataframe["zipcode"].astype(str)
    return dataframe


def run_preprocessing_pipeline() -> Tuple[pd.DataFrame, Dict]:
    raw_df = load_raw_dataset()
    cleaned_df, report = clean_dataset(raw_df)
    save_processed_dataset(cleaned_df, report)
    return cleaned_df, report


if __name__ == "__main__":
    processed_df, cleaning_summary = run_preprocessing_pipeline()
    print(f"Processed dataset shape: {processed_df.shape}")
    print(json.dumps(cleaning_summary, indent=2))
