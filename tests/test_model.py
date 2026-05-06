"""Tests for model loading and prediction helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd

from api.main import build_inference_frame
from src.churn_model import TrainingBundle


@dataclass
class DummyModel:
    """Simple prediction stub used for model-loading tests."""

    def predict_proba(self, frame: pd.DataFrame):
        """Return deterministic class probabilities."""
        return [[0.25, 0.75] for _ in range(len(frame))]


def test_build_inference_frame_columns() -> None:
    """Inference helper should produce the training feature schema."""
    frame = build_inference_frame(recency=10, frequency=4, monetary=100.0, cluster=1)
    assert frame.shape == (1, 7)
    assert "AvgOrderValue" in frame.columns


def test_training_bundle_round_trip(tmp_path: Path) -> None:
    """Saved training bundles should load back with the same structure."""
    bundle = TrainingBundle(model=DummyModel(), metrics={"auc_roc": 0.9}, feature_columns=["Recency"])
    path = tmp_path / "bundle.pkl"
    joblib.dump(bundle, path)
    loaded = joblib.load(path)
    assert loaded.metrics["auc_roc"] == 0.9
    assert loaded.model.predict_proba(pd.DataFrame([{"Recency": 1}]))[0][1] == 0.75
