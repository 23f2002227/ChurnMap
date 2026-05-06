"""Utility helpers for the customer segmentation project."""

from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from loguru import logger


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
PLOTS_DIR = OUTPUTS_DIR / "plots"
MLFLOW_DIR = PROJECT_ROOT / "mlflow_tracking"
MPLCONFIG_DIR = PROJECT_ROOT / ".cache" / "matplotlib"


def configure_logging() -> None:
    """Configure a consistent Loguru logger for the project."""
    logger.remove()
    logger.add(
        sys.stderr,
        level=os.getenv("LOG_LEVEL", "INFO"),
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} | {message}",
    )


def ensure_directories() -> None:
    """Create all runtime directories required by the project."""
    for directory in [DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, OUTPUTS_DIR, PLOTS_DIR, MLFLOW_DIR, MPLCONFIG_DIR]:
        directory.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIG_DIR))


def seed_everything(seed: int = 42) -> None:
    """Seed common random number generators for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def save_joblib(obj: Any, path: Path) -> None:
    """Persist a Python object to disk with joblib."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)
    logger.info("Saved artifact to {}", path)


def save_json(payload: dict[str, Any], path: Path) -> None:
    """Persist JSON serializable data to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("Saved JSON artifact to {}", path)


def load_json(path: Path) -> dict[str, Any]:
    """Load JSON data from disk."""
    return json.loads(path.read_text(encoding="utf-8"))


configure_logging()
ensure_directories()
