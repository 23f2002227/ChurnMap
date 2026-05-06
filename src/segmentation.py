"""Customer segmentation with K-Means and business-friendly labels."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from loguru import logger
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score

from src.utils import PLOTS_DIR, PROCESSED_DATA_DIR, save_joblib, save_json


CLUSTERED_OUTPUT_PATH = PROCESSED_DATA_DIR / "clustered_customers.csv"
KMEANS_OUTPUT_PATH = Path(__file__).resolve().parents[1] / "models" / "kmeans_model.pkl"
SEGMENT_MAP_OUTPUT_PATH = Path(__file__).resolve().parents[1] / "models" / "segment_mapping.json"
PCA_OUTPUT_PATH = Path(__file__).resolve().parents[1] / "models" / "pca_model.pkl"


@dataclass
class SegmentationArtifacts:
    """Artifacts produced by the segmentation workflow."""

    clustered_df: pd.DataFrame
    kmeans_model: KMeans
    pca_model: PCA
    segment_mapping: dict[int, str]
    optimal_k: int


def evaluate_kmeans(scaled_rfm: pd.DataFrame, k_range: range = range(2, 11), random_state: int = 42) -> pd.DataFrame:
    """Run K-Means across a range of cluster counts and collect diagnostics."""
    rows: list[dict[str, float]] = []
    for k in k_range:
        model = KMeans(n_clusters=k, random_state=random_state, n_init=20)
        labels = model.fit_predict(scaled_rfm)
        score = silhouette_score(scaled_rfm, labels)
        rows.append({"k": k, "inertia": float(model.inertia_), "silhouette": float(score)})
        logger.info("Evaluated KMeans with k={} inertia={} silhouette={}", k, model.inertia_, score)
    return pd.DataFrame(rows)


def plot_kmeans_diagnostics(metrics_df: pd.DataFrame) -> None:
    """Save elbow and silhouette plots to disk."""
    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(10, 4))
    plt.plot(metrics_df["k"], metrics_df["inertia"], marker="o")
    plt.title("K-Means Elbow Curve")
    plt.xlabel("Number of clusters (k)")
    plt.ylabel("Inertia")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "elbow_curve.png", dpi=200)
    plt.close()

    plt.figure(figsize=(10, 4))
    plt.plot(metrics_df["k"], metrics_df["silhouette"], marker="o", color="#2b6cb0")
    plt.title("K-Means Silhouette Scores")
    plt.xlabel("Number of clusters (k)")
    plt.ylabel("Silhouette score")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "silhouette_scores.png", dpi=200)
    plt.close()


def select_optimal_k(metrics_df: pd.DataFrame) -> int:
    """Choose the cluster count with the best silhouette score."""
    optimal_k = int(metrics_df.sort_values(["silhouette", "k"], ascending=[False, True]).iloc[0]["k"])
    logger.info("Selected optimal k={}", optimal_k)
    return optimal_k


def build_segment_mapping(clustered_df: pd.DataFrame) -> dict[int, str]:
    """Assign business-readable segment names from cluster-level RFM patterns."""
    summary = (
        clustered_df.groupby("cluster")[["Recency", "Frequency", "Monetary"]]
        .mean()
        .assign(score=lambda frame: frame["Frequency"] + frame["Monetary"] - frame["Recency"])
        .sort_values("score", ascending=False)
    )
    preferred_names = ["Champions", "Promising", "At Risk", "Hibernating"]
    mapping: dict[int, str] = {}
    for idx, cluster_id in enumerate(summary.index.tolist()):
        mapping[int(cluster_id)] = preferred_names[idx] if idx < len(preferred_names) else f"Segment {idx + 1}"
    logger.info("Generated segment mapping: {}", mapping)
    return mapping


def plot_cluster_projections(clustered_df: pd.DataFrame, scaled_rfm: pd.DataFrame, random_state: int = 42) -> PCA:
    """Create and save PCA and t-SNE cluster visualizations."""
    sns.set_theme(style="white")
    pca = PCA(n_components=2, random_state=random_state)
    pca_values = pca.fit_transform(scaled_rfm)
    pca_df = pd.DataFrame(pca_values, columns=["PC1", "PC2"], index=clustered_df.index)
    plot_df = pd.concat([clustered_df.reset_index(drop=True), pca_df.reset_index(drop=True)], axis=1)

    plt.figure(figsize=(8, 6))
    sns.scatterplot(data=plot_df, x="PC1", y="PC2", hue="segment", palette="Set2", alpha=0.8)
    plt.title("Customer Segments in PCA Space")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "clusters_pca.png", dpi=200)
    plt.close()

    tsne = TSNE(n_components=2, perplexity=30, init="pca", learning_rate="auto", random_state=random_state)
    tsne_values = tsne.fit_transform(scaled_rfm)
    tsne_df = pd.DataFrame(tsne_values, columns=["TSNE1", "TSNE2"], index=clustered_df.index)
    plot_df = pd.concat([clustered_df.reset_index(drop=True), tsne_df.reset_index(drop=True)], axis=1)

    plt.figure(figsize=(8, 6))
    sns.scatterplot(data=plot_df, x="TSNE1", y="TSNE2", hue="segment", palette="Set2", alpha=0.8)
    plt.title("Customer Segments in t-SNE Space")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "clusters_tsne.png", dpi=200)
    plt.close()
    return pca


def run_segmentation(features_df: pd.DataFrame, scaled_rfm: pd.DataFrame, random_state: int = 42) -> SegmentationArtifacts:
    """Fit customer segmentation, persist artifacts, and return labeled assignments."""
    metrics_df = evaluate_kmeans(scaled_rfm=scaled_rfm, random_state=random_state)
    plot_kmeans_diagnostics(metrics_df)
    optimal_k = select_optimal_k(metrics_df)
    model = KMeans(n_clusters=optimal_k, random_state=random_state, n_init=20)
    clusters = model.fit_predict(scaled_rfm)

    clustered_df = features_df.copy()
    clustered_df["cluster"] = clusters
    segment_mapping = build_segment_mapping(clustered_df)
    clustered_df["segment"] = clustered_df["cluster"].map(segment_mapping)
    clustered_df.to_csv(CLUSTERED_OUTPUT_PATH, index=False)
    logger.info("Saved clustered customers to {}", CLUSTERED_OUTPUT_PATH)

    pca = plot_cluster_projections(clustered_df=clustered_df, scaled_rfm=scaled_rfm, random_state=random_state)

    save_joblib(model, KMEANS_OUTPUT_PATH)
    save_joblib(pca, PCA_OUTPUT_PATH)
    save_json({str(key): value for key, value in segment_mapping.items()}, SEGMENT_MAP_OUTPUT_PATH)

    return SegmentationArtifacts(
        clustered_df=clustered_df,
        kmeans_model=model,
        pca_model=pca,
        segment_mapping=segment_mapping,
        optimal_k=optimal_k,
    )
