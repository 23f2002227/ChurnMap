"""FastAPI application for customer retention inference."""

from __future__ import annotations

from contextlib import asynccontextmanager

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from api.model_loader import ModelRegistry, load_registry
from api.schemas import HealthResponse, PredictionRequest, PredictionResponse, SegmentSummary
from src.data_processing import log_scale_rfm


SEGMENT_RECOMMENDATIONS = {
    "Champions": ["Enroll in loyalty program", "Offer VIP early-access promotion"],
    "Promising": ["Nudge with personalized cross-sell offer", "Send product education sequence"],
    "At Risk": ["Send win-back email campaign", "Issue time-bound discount incentive"],
    "Hibernating": ["Launch reactivation survey", "Retarget with top-selling products"],
}


registry: ModelRegistry | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Load model artifacts when the API starts."""
    global registry
    try:
        registry = load_registry()
    except FileNotFoundError:
        logger.warning("Model artifacts are not available yet. Train the pipeline before using inference endpoints.")
        registry = None
    yield


app = FastAPI(title="Customer Segmentation & Retention API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def build_inference_frame(recency: int, frequency: int, monetary: float, cluster: int) -> pd.DataFrame:
    """Build a single-row feature frame that matches training-time features."""
    avg_order_value = monetary / max(frequency, 1)
    purchase_frequency_rate = frequency / (recency + 1)
    customer_age_days = recency + frequency
    return pd.DataFrame(
        [
            {
                "Recency": recency,
                "Frequency": frequency,
                "Monetary": monetary,
                "AvgOrderValue": avg_order_value,
                "PurchaseFrequencyRate": purchase_frequency_rate,
                "CustomerAgeDays": customer_age_days,
                "cluster": cluster,
            }
        ]
    )


def infer_segment(recency: int, frequency: int, monetary: float) -> tuple[int, str]:
    """Assign the most likely segment from the saved clustering model."""
    if registry is None:
        raise HTTPException(status_code=503, detail="Model registry is unavailable. Train the project first.")
    rfm = pd.DataFrame([{"Recency": recency, "Frequency": frequency, "Monetary": monetary}])
    scaled = registry.rfm_scaler.transform(log_scale_rfm(rfm))
    cluster = int(registry.kmeans_model.predict(scaled)[0])
    segment = registry.segment_mapping.get(cluster, f"Segment {cluster}")
    return cluster, segment


def calculate_risk_level(probability: float) -> str:
    """Translate churn probability into an interpretable business risk band."""
    if probability >= 0.7:
        return "High"
    if probability >= 0.4:
        return "Medium"
    return "Low"


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Return service health status."""
    return HealthResponse(status="ok")


@app.get("/segments", response_model=list[SegmentSummary])
def get_segments() -> list[SegmentSummary]:
    """Return summary metrics for each segment."""
    if registry is None:
        raise HTTPException(status_code=503, detail="Model registry is unavailable. Train the project first.")

    df = registry.clustered_data.copy()
    df["churned"] = (df["Recency"] > 90).astype(int)
    summary = (
        df.groupby("segment")
        .agg(
            size=("customer_id", "count"),
            avg_recency=("Recency", "mean"),
            avg_frequency=("Frequency", "mean"),
            avg_monetary=("Monetary", "mean"),
            churn_rate=("churned", "mean"),
        )
        .reset_index()
    )
    return [
        SegmentSummary(
            segment=row["segment"],
            size=int(row["size"]),
            avg_recency=float(row["avg_recency"]),
            avg_frequency=float(row["avg_frequency"]),
            avg_monetary=float(row["avg_monetary"]),
            churn_rate=float(row["churn_rate"]),
        )
        for _, row in summary.iterrows()
    ]


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest) -> PredictionResponse:
    """Predict churn probability and return business recommendations."""
    if registry is None:
        raise HTTPException(status_code=503, detail="Model registry is unavailable. Train the project first.")

    cluster, segment = infer_segment(payload.recency, payload.frequency, payload.monetary)
    features = build_inference_frame(payload.recency, payload.frequency, payload.monetary, cluster)
    probabilities = np.asarray(registry.churn_bundle.model.predict_proba(features), dtype=float)
    probability = float(probabilities[0, 1])
    risk_level = calculate_risk_level(probability)
    recommendations = SEGMENT_RECOMMENDATIONS.get(segment, ["Review customer outreach strategy"])
    return PredictionResponse(
        segment=segment,
        churn_probability=round(float(np.clip(probability, 0.0, 1.0)), 4),
        risk_level=risk_level,
        recommendations=recommendations,
    )
