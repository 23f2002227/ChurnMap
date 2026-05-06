"""Model loading utilities for the FastAPI service."""

from __future__ import annotations

from dataclasses import dataclass

import joblib
import pandas as pd
from loguru import logger

from src.churn_model import TrainingBundle
from src.utils import MODELS_DIR, PROCESSED_DATA_DIR, load_json


@dataclass
class ModelRegistry:
    """Loaded model artifacts used by the API and dashboard."""

    churn_bundle: TrainingBundle
    rfm_scaler: object
    kmeans_model: object
    segment_mapping: dict[int, str]
    clustered_data: pd.DataFrame


def load_registry() -> ModelRegistry:
    """Load persisted artifacts from disk into memory."""
    churn_bundle = joblib.load(MODELS_DIR / "churn_model.pkl")
    rfm_scaler = joblib.load(MODELS_DIR / "rfm_scaler.pkl")
    kmeans_model = joblib.load(MODELS_DIR / "kmeans_model.pkl")
    segment_mapping = {int(key): value for key, value in load_json(MODELS_DIR / "segment_mapping.json").items()}
    clustered_data = pd.read_csv(PROCESSED_DATA_DIR / "clustered_customers.csv")
    logger.info("Loaded model registry successfully")
    return ModelRegistry(
        churn_bundle=churn_bundle,
        rfm_scaler=rfm_scaler,
        kmeans_model=kmeans_model,
        segment_mapping=segment_mapping,
        clustered_data=clustered_data,
    )
