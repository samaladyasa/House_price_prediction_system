import json
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.config import (
    METRICS_PATH,
    MODEL_FEATURES,
    MODEL_PATH,
)

INPUT_BOUNDS = {
    "bedrooms": (1, 15),
    "bathrooms": (0.5, 10.0),
    "sqft_living": (250, 15000),
    "sqft_lot": (400, 1700000),
    "floors": (1.0, 4.0),
    "waterfront": (0, 1),
    "view": (0, 4),
    "condition": (1, 5),
    "grade": (1, 13),
    "sqft_basement": (0, 5000),
    "property_age": (0, 130),
    "is_renovated": (0, 1),
    "has_basement": (0, 1),
    "sqft_living15": (300, 8000),
    "sqft_lot15": (400, 900000),
    "lat": (47.10, 47.80),
    "long": (-122.60, -121.30),
}


def load_trained_model(path: Path = MODEL_PATH) -> Pipeline:
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {path}. "
            "Run python -m src.model_training to generate the model file."
        )
    return joblib.load(path)


def load_model_metrics(path: Path = METRICS_PATH) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"Model metrics file not found at {path}. "
            "Run python -m src.model_training to generate evaluation metrics."
        )
    with path.open("r", encoding="utf-8") as metrics_file:
        return json.load(metrics_file)


def validate_property_inputs(inputs: Dict[str, Any]) -> Tuple[bool, str]:
    missing_fields = [field for field in MODEL_FEATURES if field not in inputs]
    if missing_fields:
        return False, f"Missing required input fields: {', '.join(missing_fields)}"

    for field, (low, high) in INPUT_BOUNDS.items():
        value = inputs[field]
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            return False, f"Field '{field}' must be numeric."
        if np.isnan(value) or np.isinf(value):
            return False, f"Field '{field}' must be a finite number."
        if value < low or value > high:
            return (
                False,
                f"Field '{field}' must be between {low} and {high} (received {value}).",
            )

    zipcode = str(inputs["zipcode"]).strip()
    if len(zipcode) != 5 or not zipcode.isdigit():
        return False, "Field 'zipcode' must be a valid 5-digit ZIP code."

    if float(inputs["sqft_living"]) < float(inputs["sqft_basement"]):
        return False, "Living area cannot be smaller than basement area."

    return True, "Valid"


def build_input_dataframe(inputs: Dict[str, Any]) -> pd.DataFrame:
    ordered_record = {}
    for field in MODEL_FEATURES:
        if field == "zipcode":
            ordered_record[field] = str(inputs[field]).strip()
        else:
            ordered_record[field] = float(inputs[field])
    return pd.DataFrame([ordered_record], columns=MODEL_FEATURES)


def predict_house_price(
    inputs: Dict[str, Any],
    model: Pipeline = None,
) -> Dict[str, Any]:
    is_valid, message = validate_property_inputs(inputs)
    if not is_valid:
        raise ValueError(message)

    active_model = model if model is not None else load_trained_model()
    input_df = build_input_dataframe(inputs)
    raw_prediction = float(active_model.predict(input_df)[0])
    predicted_price = max(raw_prediction, 0.0)
    price_per_sqft = predicted_price / float(inputs["sqft_living"])

    return {
        "predicted_price": round(predicted_price, 2),
        "raw_prediction": round(raw_prediction, 2),
        "price_per_sqft": round(price_per_sqft, 2),
        "input_features": input_df.iloc[0].to_dict(),
    }


def generate_prediction_explanation(
    inputs: Dict[str, Any],
    predicted_price: float,
    median_dataset_price: float,
) -> str:
    diff = predicted_price - median_dataset_price
    pct_diff = (diff / median_dataset_price) * 100.0 if median_dataset_price else 0.0
    direction = "above" if diff >= 0 else "below"

    highlights = []
    if float(inputs["waterfront"]) == 1:
        highlights.append("waterfront frontage adds a substantial premium")
    if float(inputs["grade"]) >= 9:
        highlights.append(f"high construction grade ({int(inputs['grade'])}/13) increases valuation")
    elif float(inputs["grade"]) <= 6:
        highlights.append(f"modest construction grade ({int(inputs['grade'])}/13) tempers valuation")
    if float(inputs["sqft_living"]) >= 2800:
        highlights.append(f"generous living space ({int(inputs['sqft_living']):,} sq ft) drives price higher")
    if float(inputs["view"]) >= 3:
        highlights.append(f"strong view rating ({int(inputs['view'])}/4) contributes positively")
    if float(inputs["is_renovated"]) == 1:
        highlights.append("documented renovation history supports a higher estimate")

    summary = (
        f"The predicted valuation is ${abs(diff):,.0f} ({abs(pct_diff):.1f}%) {direction} "
        f"the cleaned King County median price of ${median_dataset_price:,.0f}, "
        f"using ZIP code {inputs['zipcode']} and all {len(MODEL_FEATURES) - 1} structural, quality, and location attributes."
    )
    if highlights:
        summary += " Key influences: " + "; ".join(highlights) + "."
    return summary
