import joblib

from src.config import MODEL_FEATURES, MODEL_PATH, TARGET_COLUMN
from src.data_preprocessing import load_processed_dataset
from src.model_training import train_and_evaluate


def test_model_training_pipeline_produces_valid_metrics():
    dataset = load_processed_dataset().head(1500)
    pipeline, metadata, comparison_df = train_and_evaluate(
        dataframe=dataset,
        save_artifacts=False,
    )
    assert pipeline is not None
    assert metadata["algorithm"] == "Linear Regression"
    assert metadata["test_metrics"]["mae"] > 0
    assert metadata["test_metrics"]["mse"] > 0
    assert metadata["test_metrics"]["rmse"] > 0
    assert -1.0 <= metadata["test_metrics"]["r2_score"] <= 1.0
    assert len(comparison_df) == 25


def test_saved_model_serialization_and_reload(tmp_path):
    dataset = load_processed_dataset().head(600)
    pipeline, _, _ = train_and_evaluate(dataframe=dataset, save_artifacts=False)
    model_file = tmp_path / "temp_model.joblib"
    joblib.dump(pipeline, model_file)
    assert model_file.exists()

    reloaded = joblib.load(model_file)
    predictions = reloaded.predict(dataset[MODEL_FEATURES].head(5))
    assert len(predictions) == 5
    assert all(val > 0 for val in predictions)


def test_production_model_file_exists_and_loads():
    assert MODEL_PATH.exists()
    reloaded = joblib.load(MODEL_PATH)
    dataset = load_processed_dataset()
    sample = dataset[MODEL_FEATURES].head(3)
    predictions = reloaded.predict(sample)
    assert len(predictions) == 3
    assert TARGET_COLUMN in dataset.columns
