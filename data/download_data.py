"""Download the UCI Online Retail dataset or create a local demo fallback."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
from loguru import logger

from src.utils import DATA_DIR, ensure_directories


DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00352/Online%20Retail.xlsx"
RAW_DATA_PATH = DATA_DIR / "Online Retail.xlsx"


def generate_synthetic_online_retail_dataset(destination: Path = RAW_DATA_PATH, seed: int = 42) -> Path:
    """Create a deterministic retail-like dataset when the real download is unavailable."""
    rng = np.random.default_rng(seed)
    base_date = datetime(2011, 1, 1)
    customer_ids = np.arange(10000, 10800)
    rows: list[dict[str, object]] = []
    invoice_counter = 1

    for customer_id in customer_ids:
        n_orders = int(rng.integers(1, 12))
        order_days = np.sort(rng.integers(0, 365, size=n_orders))
        for day_offset in order_days:
            invoice_no = f"{invoice_counter:06d}"
            invoice_counter += 1
            n_items = int(rng.integers(1, 6))
            invoice_date = base_date + timedelta(days=int(day_offset), hours=int(rng.integers(0, 24)))
            for _ in range(n_items):
                quantity = int(rng.integers(1, 10))
                unit_price = float(np.round(rng.uniform(1.5, 80.0), 2))
                stock_id = int(rng.integers(10000, 99999))
                rows.append(
                    {
                        "InvoiceNo": invoice_no,
                        "StockCode": f"S{stock_id}",
                        "Description": f"Product {stock_id}",
                        "Quantity": quantity,
                        "InvoiceDate": invoice_date,
                        "UnitPrice": unit_price,
                        "CustomerID": int(customer_id),
                        "Country": rng.choice(["United Kingdom", "Germany", "France", "Netherlands"]),
                    }
                )

    df = pd.DataFrame(rows)
    destination.parent.mkdir(parents=True, exist_ok=True)
    df.to_excel(destination, index=False)
    logger.warning(
        "Network download unavailable. Generated synthetic retail dataset at {} for local demo and testing use.",
        destination,
    )
    return destination


def download_online_retail_dataset(destination: Path = RAW_DATA_PATH) -> Path:
    """Download the Online Retail dataset if available, else generate a local fallback."""
    ensure_directories()
    if destination.exists():
        logger.info("Dataset already exists at {}", destination)
        return destination

    logger.info("Downloading dataset from {}", DATA_URL)
    try:
        urlretrieve(DATA_URL, destination)
        logger.info("Downloaded dataset to {}", destination)
        return destination
    except URLError as exc:
        logger.warning("Could not download dataset because of network error: {}", exc)
        return generate_synthetic_online_retail_dataset(destination)


if __name__ == "__main__":
    download_online_retail_dataset()
