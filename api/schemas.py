"""Pydantic schemas for the prediction API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    """Request payload for churn and segment prediction."""

    recency: int = Field(..., ge=0, description="Days since the customer's last purchase.")
    frequency: int = Field(..., ge=1, description="Number of distinct orders placed by the customer.")
    monetary: float = Field(..., gt=0, description="Total monetary value spent by the customer in GBP.")


class PredictionResponse(BaseModel):
    """Response payload for churn and segment prediction."""

    segment: str
    churn_probability: float = Field(..., ge=0.0, le=1.0)
    risk_level: Literal["Low", "Medium", "High"]
    recommendations: list[str]


class SegmentSummary(BaseModel):
    """Summary of a single customer segment."""

    segment: str
    size: int
    avg_recency: float
    avg_frequency: float
    avg_monetary: float
    churn_rate: float


class HealthResponse(BaseModel):
    """Service health response."""

    status: str
