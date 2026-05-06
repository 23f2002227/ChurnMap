"""Data cleaning and feature engineering for the Online Retail dataset."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.preprocessing import StandardScaler

from src.utils import PROCESSED_DATA_DIR, save_joblib


RAW_DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "Online Retail.xlsx"
RFM_OUTPUT_PATH = PROCESSED_DATA_DIR / "rfm_features.csv"
SCALER_OUTPUT_PATH = Path(__file__).resolve().parents[1] / "models" / "rfm_scaler.pkl"


@dataclass
class ProcessedData:
    """Container for processed customer features and scaling artifacts."""

    features: pd.DataFrame
    scaled_features: pd.DataFrame
    scaler: StandardScaler
    snapshot_date: pd.Timestamp


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw Excel dataset from disk."""
    logger.info("Loading raw dataset from {}", path)
    df = pd.read_excel(path, engine="openpyxl")
    return df


def clean_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """Clean transaction-level retail data and remove invalid rows."""
    cleaned = df.copy()
    cleaned = cleaned.dropna(subset=["CustomerID", "InvoiceDate", "Quantity", "UnitPrice"])
    cleaned["CustomerID"] = pd.to_numeric(cleaned["CustomerID"], errors="coerce")
    cleaned = cleaned.dropna(subset=["CustomerID"])
    cleaned = cleaned[(cleaned["Quantity"] > 0) & (cleaned["UnitPrice"] > 0)]
    cleaned["InvoiceNo"] = cleaned["InvoiceNo"].astype(str)
    cleaned = cleaned[~cleaned["InvoiceNo"].str.startswith("C", na=False)]
    cleaned["InvoiceDate"] = pd.to_datetime(cleaned["InvoiceDate"])
    cleaned["CustomerID"] = cleaned["CustomerID"].astype(int).astype(str)
    cleaned["TotalPrice"] = cleaned["Quantity"] * cleaned["UnitPrice"]
    logger.info("Cleaned transactions down to {} rows", len(cleaned))
    return cleaned


def compute_rfm_features(df: pd.DataFrame, snapshot_date: pd.Timestamp | None = None) -> pd.DataFrame:
    """Aggregate customer transactions into RFM and companion retention features."""
    if snapshot_date is None:
        snapshot_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

    grouped = df.groupby("CustomerID").agg(
        last_purchase=("InvoiceDate", "max"),
        first_purchase=("InvoiceDate", "min"),
        frequency=("InvoiceNo", "nunique"),
        monetary=("TotalPrice", "sum"),
    )
    grouped["recency"] = (snapshot_date - grouped["last_purchase"]).dt.days.astype(int)
    grouped["customer_age_days"] = (snapshot_date - grouped["first_purchase"]).dt.days.clip(lower=1).astype(int)
    grouped["avg_order_value"] = grouped["monetary"] / grouped["frequency"].clip(lower=1)
    grouped["purchase_frequency_rate"] = grouped["frequency"] / (grouped["recency"] + 1)

    features = (
        grouped.reset_index()[  # keep column order explicit for downstream use
            [
                "CustomerID",
                "recency",
                "frequency",
                "monetary",
                "avg_order_value",
                "purchase_frequency_rate",
                "customer_age_days",
            ]
        ]
        .rename(
            columns={
                "CustomerID": "customer_id",
                "recency": "Recency",
                "frequency": "Frequency",
                "monetary": "Monetary",
                "avg_order_value": "AvgOrderValue",
                "purchase_frequency_rate": "PurchaseFrequencyRate",
                "customer_age_days": "CustomerAgeDays",
            }
        )
    )
    logger.info("Engineered customer features for {} customers", len(features))
    return features


def log_scale_rfm(rfm_df: pd.DataFrame) -> pd.DataFrame:
    """Apply a log1p transform to the positive RFM metrics."""
    transformed = rfm_df.copy()
    for column in ["Recency", "Frequency", "Monetary"]:
        transformed[column] = np.log1p(transformed[column])
    return transformed


def scale_rfm_features(rfm_df: pd.DataFrame, scaler: StandardScaler | None = None) -> tuple[pd.DataFrame, StandardScaler]:
    """Standard-scale log-transformed RFM features for clustering."""
    transformed = log_scale_rfm(rfm_df[["Recency", "Frequency", "Monetary"]])
    if scaler is None:
        scaler = StandardScaler()
        values = scaler.fit_transform(transformed)
    else:
        values = scaler.transform(transformed)

    scaled = pd.DataFrame(values, columns=["Recency", "Frequency", "Monetary"], index=rfm_df.index)
    return scaled, scaler


def save_processed_features(features: pd.DataFrame, path: Path = RFM_OUTPUT_PATH) -> Path:
    """Save processed customer features to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(path, index=False)
    logger.info("Saved processed features to {}", path)
    return path


def process_online_retail_data(raw_path: Path = RAW_DATA_PATH) -> ProcessedData:
    """Load, clean, engineer, scale, and persist customer-level features."""
    raw_df = load_raw_data(raw_path)
    cleaned_df = clean_transactions(raw_df)
    snapshot_date = cleaned_df["InvoiceDate"].max() + pd.Timedelta(days=1)
    features = compute_rfm_features(cleaned_df, snapshot_date=snapshot_date)
    scaled_features, scaler = scale_rfm_features(features)
    save_processed_features(features)
    save_joblib(scaler, SCALER_OUTPUT_PATH)
    return ProcessedData(
        features=features,
        scaled_features=scaled_features,
        scaler=scaler,
        snapshot_date=snapshot_date,
    )
