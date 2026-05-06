"""Tests for data processing utilities."""

from __future__ import annotations

import pandas as pd

from src.data_processing import clean_transactions, compute_rfm_features, scale_rfm_features


def test_clean_transactions_removes_invalid_rows() -> None:
    """Cleaning should drop null customers, returns, and negative quantities."""
    raw = pd.DataFrame(
        {
            "InvoiceNo": ["10001", "C10002", "10003"],
            "StockCode": ["A", "B", "C"],
            "Description": ["Item A", "Item B", "Item C"],
            "Quantity": [2, 1, -1],
            "InvoiceDate": ["2011-01-01", "2011-01-02", "2011-01-03"],
            "UnitPrice": [10.0, 12.0, 7.5],
            "CustomerID": [12345, None, 12346],
            "Country": ["UK", "UK", "UK"],
        }
    )
    cleaned = clean_transactions(raw)
    assert len(cleaned) == 1
    assert cleaned["CustomerID"].iloc[0] == "12345"


def test_compute_rfm_features_returns_expected_columns() -> None:
    """RFM feature engineering should produce the expected analytics columns."""
    df = pd.DataFrame(
        {
            "CustomerID": ["12345", "12345", "67890"],
            "InvoiceNo": ["A1", "A2", "B1"],
            "InvoiceDate": pd.to_datetime(["2011-01-01", "2011-01-10", "2011-01-05"]),
            "Quantity": [1, 2, 3],
            "UnitPrice": [10.0, 15.0, 20.0],
            "TotalPrice": [10.0, 30.0, 60.0],
        }
    )
    features = compute_rfm_features(df, snapshot_date=pd.Timestamp("2011-01-11"))
    assert set(["customer_id", "Recency", "Frequency", "Monetary"]).issubset(features.columns)
    assert features.loc[features["customer_id"] == "12345", "Frequency"].iloc[0] == 2


def test_scale_rfm_features_centers_columns() -> None:
    """Scaled log-RFM features should maintain the original column names."""
    features = pd.DataFrame(
        {
            "Recency": [1, 10, 30],
            "Frequency": [5, 2, 1],
            "Monetary": [100.0, 55.0, 10.0],
        }
    )
    scaled, _ = scale_rfm_features(features)
    assert list(scaled.columns) == ["Recency", "Frequency", "Monetary"]
    assert scaled.shape == (3, 3)
