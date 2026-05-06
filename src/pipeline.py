"""End-to-end training pipeline orchestration."""

from __future__ import annotations

from pathlib import Path

from loguru import logger
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data.download_data import RAW_DATA_PATH, download_online_retail_dataset
from src.churn_model import train_churn_model
from src.data_processing import process_online_retail_data
from src.segmentation import run_segmentation
from src.utils import configure_logging, seed_everything


def create_churn_pipeline() -> Pipeline:
    """Create the sklearn pipeline used for churn modeling."""
    numeric_features = [
        "Recency",
        "Frequency",
        "Monetary",
        "AvgOrderValue",
        "PurchaseFrequencyRate",
        "CustomerAgeDays",
        "cluster",
    ]
    preprocessor = ColumnTransformer(
        transformers=[("numeric", StandardScaler(), numeric_features)],
        remainder="drop",
    )
    return Pipeline(steps=[("preprocessor", preprocessor)])


def run_training_pipeline(raw_data_path: Path = RAW_DATA_PATH, random_state: int = 42) -> dict[str, float]:
    """Execute the full workflow from data acquisition through model training."""
    configure_logging()
    seed_everything(random_state)

    if not raw_data_path.exists():
        logger.info("Raw data not found. Downloading dataset first.")
        download_online_retail_dataset(raw_data_path)

    processed = process_online_retail_data(raw_data_path)
    segmentation = run_segmentation(processed.features, processed.scaled_features, random_state=random_state)
    metrics = train_churn_model(segmentation.clustered_df, random_state=random_state)
    logger.info("Training pipeline complete with metrics: {}", metrics)
    return metrics


if __name__ == "__main__":
    run_training_pipeline()
