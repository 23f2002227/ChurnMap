"""FastAPI endpoint tests."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from fastapi.testclient import TestClient

import api.main as api_main
from api.model_loader import ModelRegistry
from src.churn_model import TrainingBundle


@dataclass
class DummyBundleModel:
    """Stub model returning fixed churn probabilities."""

    def predict_proba(self, frame: pd.DataFrame):
        """Return stable scores for tests."""
        return [[0.3, 0.7] for _ in range(len(frame))]


@dataclass
class DummyScaler:
    """Stub scaler that returns the input values unchanged."""

    def transform(self, frame):
        """Return unchanged values."""
        return frame


@dataclass
class DummyKMeans:
    """Stub clustering model that always predicts cluster zero."""

    def predict(self, frame):
        """Return a deterministic cluster assignment."""
        return [0 for _ in range(len(frame))]


def build_test_registry() -> ModelRegistry:
    """Construct an in-memory registry for endpoint tests."""
    clustered = pd.DataFrame(
        {
            "customer_id": ["1", "2"],
            "Recency": [10, 120],
            "Frequency": [5, 1],
            "Monetary": [200.0, 30.0],
            "AvgOrderValue": [40.0, 30.0],
            "PurchaseFrequencyRate": [0.45, 0.01],
            "CustomerAgeDays": [15, 121],
            "cluster": [0, 1],
            "segment": ["Champions", "At Risk"],
        }
    )
    return ModelRegistry(
        churn_bundle=TrainingBundle(
            model=DummyBundleModel(),
            metrics={"auc_roc": 0.88},
            feature_columns=["Recency"],
        ),
        rfm_scaler=DummyScaler(),
        kmeans_model=DummyKMeans(),
        segment_mapping={0: "Champions", 1: "At Risk"},
        clustered_data=clustered,
    )


def test_health_endpoint() -> None:
    """Health endpoint should return ok."""
    client = TestClient(api_main.app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_segments_endpoint() -> None:
    """Segments endpoint should summarize the loaded customer clusters."""
    api_main.registry = build_test_registry()
    client = TestClient(api_main.app)
    response = client.get("/segments")
    assert response.status_code == 200
    assert len(response.json()) == 2


def test_predict_endpoint() -> None:
    """Predict endpoint should return a segment, risk level, and recommendations."""
    api_main.registry = build_test_registry()
    client = TestClient(api_main.app)
    response = client.post("/predict", json={"recency": 20, "frequency": 4, "monetary": 150.0})
    payload = response.json()
    assert response.status_code == 200
    assert payload["segment"] == "Champions"
    assert payload["risk_level"] == "High"
    assert isinstance(payload["recommendations"], list)
