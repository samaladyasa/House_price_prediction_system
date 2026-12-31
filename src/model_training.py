import json
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.config import (
    CATEGORICAL_FEATURES,
    METRICS_PATH,
    MODEL_FEATURES,
    MODEL_PATH,
    MODELS_DIR,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
)
from src.data_preprocessing import build_preprocessor, load_processed_dataset
from src.model_evaluation import (
    compute_regression_metrics,
    save_actual_vs_predicted_plot,
    save_feature_coefficients_plot,
    save_residual_analysis_plot,
)


def extract_coefficients(pipeline: Pipeline) -> pd.DataFrame:
    preprocessor = pipeline.named_steps["preprocessor"]
    regressor = pipeline.named_steps["regressor"]
    encoder = preprocessor.named_transformers_["categorical"].named_steps["encoder"]
    encoded_cat_names = list(encoder.get_feature_names_out(CATEGORICAL_FEATURES))
    all_feature_names = NUMERIC_FEATURES + encoded_cat_names
    return (
        pd.DataFrame(
            {
                "feature": all_feature_names,
                "coefficient": regressor.coef_,
            }
        )
        .sort_values("coefficient", key=np.abs, ascending=False)
        .reset_index(drop=True)
    )


def build_training_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("regressor", LinearRegression()),
        ]
    )


def train_and_evaluate(
    dataframe: pd.DataFrame = None,
    save_artifacts: bool = True,
) -> Tuple[Pipeline, Dict, pd.DataFrame]:
    data = dataframe if dataframe is not None else load_processed_dataset()
    x_data = data[MODEL_FEATURES].copy()
    y_data = data[TARGET_COLUMN].copy()

    x_train, x_test, y_train, y_test = train_test_split(
        x_data,
        y_data,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    pipeline = build_training_pipeline()
    pipeline.fit(x_train, y_train)

    y_train_pred = pipeline.predict(x_train)
    y_test_pred = pipeline.predict(x_test)

    train_metrics = compute_regression_metrics(y_train, y_train_pred)
    test_metrics = compute_regression_metrics(y_test, y_test_pred)
    coefficients_df = extract_coefficients(pipeline)

    numeric_coefs = coefficients_df.loc[
        ~coefficients_df["feature"].str.startswith("zipcode_")
    ].head(15)
    zipcode_coefs = coefficients_df.loc[
        coefficients_df["feature"].str.startswith("zipcode_")
    ].copy()

    comparison_df = pd.DataFrame(
        {
            "actual_price": y_test.values[:25],
            "predicted_price": np.round(y_test_pred[:25], 2),
            "error": np.round(y_test.values[:25] - y_test_pred[:25], 2),
        }
    )

    metadata = {
        "algorithm": "Linear Regression",
        "target_column": TARGET_COLUMN,
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "total_samples": int(len(data)),
        "train_samples": int(len(x_train)),
        "test_samples": int(len(x_test)),
        "num_input_features": len(MODEL_FEATURES),
        "num_transformed_features": int(len(coefficients_df)),
        "intercept": round(float(pipeline.named_steps["regressor"].intercept_), 2),
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "top_numeric_coefficients": [
            {
                "feature": row["feature"],
                "coefficient": round(float(row["coefficient"]), 2),
            }
            for _, row in numeric_coefs.iterrows()
        ],
        "top_positive_zipcodes": [
            {
                "zipcode": row["feature"].replace("zipcode_", ""),
                "coefficient": round(float(row["coefficient"]), 2),
            }
            for _, row in zipcode_coefs.sort_values(
                "coefficient", ascending=False
            )
            .head(5)
            .iterrows()
        ],
        "top_negative_zipcodes": [
            {
                "zipcode": row["feature"].replace("zipcode_", ""),
                "coefficient": round(float(row["coefficient"]), 2),
            }
            for _, row in zipcode_coefs.sort_values(
                "coefficient", ascending=True
            )
            .head(5)
            .iterrows()
        ],
        "sample_predictions": comparison_df.to_dict(orient="records"),
    }

    if save_artifacts:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipeline, MODEL_PATH)
        with METRICS_PATH.open("w", encoding="utf-8") as metrics_file:
            json.dump(metadata, metrics_file, indent=2)
        save_actual_vs_predicted_plot(y_test, y_test_pred)
        save_residual_analysis_plot(y_test, y_test_pred)
        save_feature_coefficients_plot(coefficients_df)

    return pipeline, metadata, comparison_df


if __name__ == "__main__":
    _, metrics_summary, _ = train_and_evaluate(save_artifacts=True)
    print(json.dumps(metrics_summary["test_metrics"], indent=2))
