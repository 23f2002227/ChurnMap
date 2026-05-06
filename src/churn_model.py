"""Churn modeling with XGBoost, Optuna, MLflow, and SHAP."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import optuna
import pandas as pd
import shap
from loguru import logger
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.utils import MLFLOW_DIR, MODELS_DIR, PLOTS_DIR, save_json


MODEL_OUTPUT_PATH = MODELS_DIR / "churn_model.pkl"
METRICS_OUTPUT_PATH = MODELS_DIR / "metrics.json"


@dataclass
class TrainingBundle:
    """Packaged training outputs for inference and reporting."""

    model: Pipeline
    metrics: dict[str, float]
    feature_columns: list[str]


def prepare_churn_dataset(clustered_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Build modeling features and churn labels from clustered customer data."""
    modeling_df = clustered_df.copy()
    modeling_df["churned"] = (modeling_df["Recency"] > 90).astype(int)
    features = modeling_df[
        [
            "Recency",
            "Frequency",
            "Monetary",
            "AvgOrderValue",
            "PurchaseFrequencyRate",
            "CustomerAgeDays",
            "cluster",
        ]
    ].copy()
    target = modeling_df["churned"]
    return features, target


def build_model_pipeline(scale_pos_weight: float, params: dict[str, float | int]) -> Pipeline:
    """Construct the sklearn pipeline used for churn classification."""
    feature_columns = [
        "Recency",
        "Frequency",
        "Monetary",
        "AvgOrderValue",
        "PurchaseFrequencyRate",
        "CustomerAgeDays",
        "cluster",
    ]
    preprocessor = ColumnTransformer(
        transformers=[("numeric", StandardScaler(), feature_columns)],
        remainder="drop",
    )
    classifier = XGBClassifier(
        objective="binary:logistic",
        eval_metric="auc",
        random_state=42,
        scale_pos_weight=scale_pos_weight,
        n_estimators=int(params["n_estimators"]),
        max_depth=int(params["max_depth"]),
        learning_rate=float(params["learning_rate"]),
        subsample=float(params["subsample"]),
        colsample_bytree=float(params["colsample_bytree"]),
        min_child_weight=float(params["min_child_weight"]),
        reg_lambda=float(params["reg_lambda"]),
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("model", classifier)])


def tune_hyperparameters(X_train: pd.DataFrame, y_train: pd.Series, n_trials: int = 50) -> dict[str, float | int]:
    """Tune XGBoost hyperparameters with Optuna using AUC as the objective."""
    positive = max(int(y_train.sum()), 1)
    negative = max(int((1 - y_train).sum()), 1)
    scale_pos_weight = negative / positive

    def objective(trial: optuna.Trial) -> float:
        """Optimize mean cross-validated ROC AUC."""
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500),
            "max_depth": trial.suggest_int("max_depth", 2, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 10.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }
        pipeline = build_model_pipeline(scale_pos_weight=scale_pos_weight, params=params)
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=None)
        return float(np.mean(scores))

    study = optuna.create_study(direction="maximize", study_name="churn_xgboost_optuna")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    logger.info("Optuna best score={} params={}", study.best_value, study.best_params)
    return study.best_params


def evaluate_model(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, float]:
    """Evaluate classification performance and save diagnostic plots."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    metrics = {
        "auc_roc": float(roc_auc_score(y_test, y_prob)),
        "f1": float(f1_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
    }

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, label=f"AUC = {metrics['auc_roc']:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="grey")
    plt.title("ROC Curve")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "roc_curve.png", dpi=200)
    plt.close()

    disp = ConfusionMatrixDisplay.from_predictions(y_test, y_pred, cmap="Blues")
    disp.ax_.set_title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "confusion_matrix.png", dpi=200)
    plt.close()
    return metrics


def generate_shap_plots(model: Pipeline, X_train: pd.DataFrame) -> None:
    """Create SHAP global feature importance plots for the fitted classifier."""
    transformed = model.named_steps["preprocessor"].transform(X_train)
    feature_names = model.named_steps["preprocessor"].get_feature_names_out()
    classifier = model.named_steps["model"]
    explainer = shap.TreeExplainer(classifier)
    shap_values = explainer.shap_values(transformed)

    plt.figure()
    shap.summary_plot(shap_values, transformed, feature_names=feature_names, plot_type="bar", show=False)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "shap_feature_importance.png", dpi=200, bbox_inches="tight")
    plt.close()

    plt.figure()
    shap.summary_plot(shap_values, transformed, feature_names=feature_names, show=False)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "shap_beeswarm.png", dpi=200, bbox_inches="tight")
    plt.close()


def train_churn_model(clustered_df: pd.DataFrame, random_state: int = 42) -> dict[str, float]:
    """Train, evaluate, track, and save the churn model and supporting artifacts."""
    mlflow.set_tracking_uri(f"file://{MLFLOW_DIR.resolve()}")
    mlflow.set_experiment("customer-retention-analysis")

    X, y = prepare_churn_dataset(clustered_df)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=random_state,
    )

    n_trials = int(os.getenv("OPTUNA_TRIALS", "50"))
    best_params = tune_hyperparameters(X_train, y_train, n_trials=n_trials)
    positive = max(int(y_train.sum()), 1)
    negative = max(int((1 - y_train).sum()), 1)
    scale_pos_weight = negative / positive
    model = build_model_pipeline(scale_pos_weight=scale_pos_weight, params=best_params)

    with mlflow.start_run(run_name="xgboost_churn_model"):
        model.fit(X_train, y_train)
        metrics = evaluate_model(model, X_test, y_test)
        generate_shap_plots(model, X_train)

        mlflow.log_params(best_params)
        mlflow.log_param("scale_pos_weight", scale_pos_weight)
        mlflow.log_metrics(metrics)
        for artifact_path in [
            PLOTS_DIR / "roc_curve.png",
            PLOTS_DIR / "confusion_matrix.png",
            PLOTS_DIR / "shap_feature_importance.png",
            PLOTS_DIR / "shap_beeswarm.png",
        ]:
            mlflow.log_artifact(str(artifact_path))
        mlflow.sklearn.log_model(model, artifact_path="churn_pipeline")

    bundle = TrainingBundle(
        model=model,
        metrics=metrics,
        feature_columns=[
            "Recency",
            "Frequency",
            "Monetary",
            "AvgOrderValue",
            "PurchaseFrequencyRate",
            "CustomerAgeDays",
            "cluster",
        ],
    )
    joblib.dump(bundle, MODEL_OUTPUT_PATH)
    save_json(metrics, METRICS_OUTPUT_PATH)
    logger.info("Saved churn model bundle to {}", MODEL_OUTPUT_PATH)
    return metrics
