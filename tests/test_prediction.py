import pytest

from src.prediction import (
    load_trained_model,
    predict_house_price,
    validate_property_inputs,
)


def build_valid_sample():
    return {
        "bedrooms": 3,
        "bathrooms": 2.25,
        "sqft_living": 2100,
        "sqft_lot": 6000,
        "floors": 2.0,
        "waterfront": 0,
        "view": 1,
        "condition": 4,
        "grade": 8,
        "sqft_basement": 400,
        "property_age": 25,
        "is_renovated": 0,
        "has_basement": 1,
        "sqft_living15": 2050,
        "sqft_lot15": 5800,
        "lat": 47.65,
        "long": -122.34,
        "zipcode": "98103",
    }


def test_validate_property_inputs_accepts_valid_payload():
    is_valid, message = validate_property_inputs(build_valid_sample())
    assert is_valid is True
    assert message == "Valid"


def test_validate_property_inputs_rejects_invalid_values():
    payload = build_valid_sample()
    payload["bedrooms"] = 0
    is_valid, _ = validate_property_inputs(payload)
    assert is_valid is False

    bad_zip = build_valid_sample()
    bad_zip["zipcode"] = "ABC"
    is_valid, _ = validate_property_inputs(bad_zip)
    assert is_valid is False


def test_predict_house_price_returns_positive_numeric_output():
    model = load_trained_model()
    result = predict_house_price(build_valid_sample(), model=model)
    assert isinstance(result["predicted_price"], float)
    assert result["predicted_price"] > 50000
    assert result["price_per_sqft"] > 0


def test_predict_house_price_raises_on_missing_feature():
    payload = build_valid_sample()
    del payload["sqft_living"]
    with pytest.raises(ValueError):
        predict_house_price(payload)
