"""Streamlit dashboard for customer segmentation and retention analysis."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import httpx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from joblib import load
from sklearn.metrics import roc_curve

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.churn_model import prepare_churn_dataset
from src.data_processing import log_scale_rfm
from src.utils import MODELS_DIR, PLOTS_DIR, PROCESSED_DATA_DIR, load_json


API_URL = os.getenv("API_URL", "http://localhost:8000")
PLOT_TEMPLATE = "plotly_white"
SEGMENT_COLORS = {
    "Champions": "#0f766e",
    "Promising": "#1d4ed8",
    "At Risk": "#dc2626",
    "Hibernating": "#7c3aed",
}


@st.cache_data
def load_dashboard_data() -> pd.DataFrame:
    """Load the clustered customer dataset for visualization."""
    path = PROCESSED_DATA_DIR / "clustered_customers.csv"
    if not path.exists():
        raise FileNotFoundError(
            "Missing processed data file: data/processed/clustered_customers.csv. "
            "Run `make train` successfully before starting the dashboard."
        )
    return pd.read_csv(path)


@st.cache_resource
def load_local_artifacts() -> tuple[object, dict[str, float]]:
    """Load the churn model bundle and saved metrics for dashboard analytics."""
    model_path = MODELS_DIR / "churn_model.pkl"
    metrics_path = MODELS_DIR / "metrics.json"
    if not model_path.exists() or not metrics_path.exists():
        raise FileNotFoundError(
            "Missing trained model artifacts in models/. Run `make train` successfully before starting the dashboard."
        )
    bundle = load(model_path)
    metrics = load_json(metrics_path)
    return bundle, metrics


def inject_styles() -> None:
    """Apply a polished visual system to the Streamlit app."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;600;700;800&display=swap');

        :root {
            --bg: #f4f7f4;
            --surface: rgba(255, 255, 255, 0.82);
            --surface-strong: #ffffff;
            --text: #0f172a;
            --muted: #4b5563;
            --line: rgba(15, 23, 42, 0.08);
            --accent: #0f766e;
            --accent-soft: #dff7f1;
            --danger: #dc2626;
        }

        .stApp {
            background:
                radial-gradient(circle at top left, rgba(15, 118, 110, 0.12), transparent 28%),
                radial-gradient(circle at top right, rgba(29, 78, 216, 0.10), transparent 22%),
                linear-gradient(180deg, #f8fbf9 0%, var(--bg) 100%);
            color: var(--text);
            font-family: "Manrope", sans-serif;
        }

        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
            max-width: 1240px;
        }

        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0f172a 0%, #111827 100%);
            border-right: 1px solid rgba(255, 255, 255, 0.06);
        }

        section[data-testid="stSidebar"] * {
            color: #e5eef7;
            font-family: "Manrope", sans-serif;
        }

        .hero {
            background: linear-gradient(135deg, rgba(15, 118, 110, 0.96), rgba(12, 74, 110, 0.94));
            border-radius: 28px;
            padding: 28px 30px;
            color: white;
            box-shadow: 0 20px 60px rgba(15, 23, 42, 0.14);
            margin-bottom: 1.2rem;
        }

        .hero h1 {
            font-size: 2.2rem;
            line-height: 1.05;
            margin-bottom: 0.5rem;
            font-weight: 800;
        }

        .hero p {
            max-width: 820px;
            margin: 0;
            color: rgba(255, 255, 255, 0.86);
            font-size: 1rem;
        }

        .section-title {
            font-size: 1.15rem;
            font-weight: 800;
            color: var(--text);
            margin: 1rem 0 0.7rem 0;
        }

        .metric-card {
            background: var(--surface);
            border: 1px solid var(--line);
            border-radius: 22px;
            padding: 18px 18px 14px 18px;
            box-shadow: 0 14px 30px rgba(15, 23, 42, 0.05);
            backdrop-filter: blur(8px);
        }

        .metric-label {
            font-size: 0.84rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: var(--muted);
            margin-bottom: 0.35rem;
        }

        .metric-value {
            font-size: 1.75rem;
            font-weight: 800;
            color: var(--text);
            margin-bottom: 0.2rem;
        }

        .metric-note {
            font-size: 0.86rem;
            color: var(--muted);
        }

        .panel {
            background: var(--surface);
            border: 1px solid var(--line);
            border-radius: 24px;
            padding: 14px 16px 8px 16px;
            box-shadow: 0 14px 30px rgba(15, 23, 42, 0.05);
            margin-bottom: 1rem;
        }

        .panel h3 {
            font-size: 1rem;
            font-weight: 800;
            margin: 0.25rem 0 0.75rem 0;
            color: var(--text);
        }

        .badge {
            display: inline-block;
            padding: 0.42rem 0.8rem;
            border-radius: 999px;
            background: var(--accent-soft);
            color: var(--accent);
            font-size: 0.84rem;
            font-weight: 700;
            margin-right: 0.5rem;
        }

        .prediction-card {
            background: linear-gradient(180deg, #ffffff 0%, #f7fbfa 100%);
            border: 1px solid rgba(15, 118, 110, 0.12);
            border-radius: 24px;
            padding: 20px;
            box-shadow: 0 18px 38px rgba(15, 23, 42, 0.06);
        }

        .prediction-title {
            font-size: 1.1rem;
            font-weight: 800;
            color: var(--text);
            margin-bottom: 0.75rem;
        }

        .stButton button, .stFormSubmitButton button {
            background: linear-gradient(135deg, #0f766e 0%, #115e59 100%);
            color: white;
            border: none;
            border-radius: 999px;
            padding: 0.7rem 1.25rem;
            font-weight: 700;
        }

        .recommendation {
            background: rgba(15, 118, 110, 0.07);
            border: 1px solid rgba(15, 118, 110, 0.10);
            border-radius: 16px;
            padding: 0.85rem 0.95rem;
            margin-bottom: 0.6rem;
            color: var(--text);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def get_color_sequence(df: pd.DataFrame) -> list[str]:
    """Return a stable ordered color sequence for segment-based charts."""
    return [SEGMENT_COLORS.get(segment, "#334155") for segment in df["segment"].dropna().unique()]


def style_plotly(fig: go.Figure) -> go.Figure:
    """Apply consistent chart styling to Plotly figures."""
    fig.update_layout(
        template=PLOT_TEMPLATE,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0)",
        margin=dict(l=20, r=20, t=60, b=20),
        font=dict(family="Manrope, sans-serif", color="#0f172a"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(255,255,255,0.0)",
        ),
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(15, 23, 42, 0.06)", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="rgba(15, 23, 42, 0.06)", zeroline=False)
    return fig


def render_hero(title: str, subtitle: str, tag: str) -> None:
    """Render the common hero block."""
    st.markdown(
        f"""
        <div class="hero">
            <div class="badge">{tag}</div>
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(label: str, value: str, note: str) -> None:
    """Render a custom KPI card."""
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def get_segment_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Build a summary table for customer segments."""
    return (
        df.assign(churned=(df["Recency"] > 90).astype(int))
        .groupby("segment")
        .agg(
            Customers=("customer_id", "count"),
            AvgRecency=("Recency", "mean"),
            AvgFrequency=("Frequency", "mean"),
            AvgMonetary=("Monetary", "mean"),
            ChurnRate=("churned", "mean"),
        )
        .reset_index()
        .sort_values("Customers", ascending=False)
    )


def fetch_prediction(recency: int, frequency: int, monetary: float) -> dict[str, object]:
    """Call the FastAPI prediction endpoint."""
    with httpx.Client(timeout=10.0) as client:
        response = client.post(
            f"{API_URL}/predict",
            json={"recency": recency, "frequency": frequency, "monetary": monetary},
        )
        response.raise_for_status()
        return response.json()


def render_overview_page(df: pd.DataFrame) -> None:
    """Render the executive overview page."""
    bundle, metrics = load_local_artifacts()
    X, y = prepare_churn_dataset(df)
    churn_scores = bundle.model.predict_proba(X)[:, 1]
    avg_clv = float(df["Monetary"].mean())
    churn_rate = float(y.mean())
    high_risk_count = int((churn_scores >= 0.7).sum())

    render_hero(
        "Customer Retention Command Center",
        "Track segment health, identify churn exposure, and turn model outputs into actions the business can use immediately.",
        "Portfolio Dashboard",
    )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_metric_card("Total Customers", f"{len(df):,}", "Distinct retail customers in the active dataset")
    with k2:
        render_metric_card("Churn Rate", f"{churn_rate:.1%}", "Customers labeled churned by the 90-day recency rule")
    with k3:
        render_metric_card("Average CLV", f"£{avg_clv:,.0f}", "Mean monetary value per customer")
    with k4:
        render_metric_card("Model AUC", f"{metrics['auc_roc']:.3f}", f"{high_risk_count:,} customers currently flagged high risk")

    left, right = st.columns([1.05, 1.4])

    with left:
        st.markdown('<div class="panel"><h3>Cluster Distribution</h3></div>', unsafe_allow_html=True)
        donut = px.pie(
            df,
            names="segment",
            hole=0.68,
            color="segment",
            color_discrete_map=SEGMENT_COLORS,
        )
        donut.update_traces(textposition="inside", textinfo="percent+label")
        donut = style_plotly(donut)
        st.plotly_chart(donut, use_container_width=True)

    with right:
        st.markdown('<div class="panel"><h3>Revenue vs. Frequency by Segment</h3></div>', unsafe_allow_html=True)
        bubble = px.scatter(
            df,
            x="Frequency",
            y="Monetary",
            size="AvgOrderValue",
            color="segment",
            color_discrete_map=SEGMENT_COLORS,
            hover_data=["customer_id", "Recency"],
            opacity=0.72,
        )
        bubble = style_plotly(bubble)
        st.plotly_chart(bubble, use_container_width=True)

    st.markdown('<div class="section-title">RFM Distribution by Segment</div>', unsafe_allow_html=True)
    long_df = df.melt(id_vars="segment", value_vars=["Recency", "Frequency", "Monetary"], var_name="Metric")
    hist = px.histogram(
        long_df,
        x="value",
        color="segment",
        color_discrete_map=SEGMENT_COLORS,
        facet_col="Metric",
        barmode="overlay",
        opacity=0.55,
    )
    hist.for_each_annotation(lambda ann: ann.update(text=ann.text.split("=")[-1]))
    hist = style_plotly(hist)
    st.plotly_chart(hist, use_container_width=True)


def render_segmentation_page(df: pd.DataFrame) -> None:
    """Render interactive segmentation analysis."""
    pca_model = load(MODELS_DIR / "pca_model.pkl")
    scaler = load(MODELS_DIR / "rfm_scaler.pkl")
    rfm_scaled = scaler.transform(log_scale_rfm(df[["Recency", "Frequency", "Monetary"]]))
    pca_values = pca_model.transform(rfm_scaled)
    pca_df = df.copy()
    pca_df["PC1"] = pca_values[:, 0]
    pca_df["PC2"] = pca_values[:, 1]

    render_hero(
        "Segmentation Explorer",
        "See how customer clusters separate in feature space and compare their purchasing behaviour side by side.",
        "Clustering",
    )

    left, right = st.columns([1.35, 1])
    with left:
        st.markdown('<div class="panel"><h3>PCA Projection of Customer Segments</h3></div>', unsafe_allow_html=True)
        scatter = px.scatter(
            pca_df,
            x="PC1",
            y="PC2",
            color="segment",
            color_discrete_map=SEGMENT_COLORS,
            hover_data=["customer_id", "Recency", "Frequency", "Monetary"],
            opacity=0.74,
        )
        scatter = style_plotly(scatter)
        st.plotly_chart(scatter, use_container_width=True)

    with right:
        st.markdown('<div class="panel"><h3>Segment Size</h3></div>', unsafe_allow_html=True)
        counts = df["segment"].value_counts().rename_axis("segment").reset_index(name="count")
        bar = px.bar(
            counts,
            x="segment",
            y="count",
            color="segment",
            color_discrete_map=SEGMENT_COLORS,
            text="count",
        )
        bar = style_plotly(bar)
        bar.update_traces(textposition="outside")
        st.plotly_chart(bar, use_container_width=True)

    st.markdown('<div class="section-title">Segment Comparison Table</div>', unsafe_allow_html=True)
    summary = get_segment_summary(df).copy()
    summary["AvgRecency"] = summary["AvgRecency"].round(1)
    summary["AvgFrequency"] = summary["AvgFrequency"].round(1)
    summary["AvgMonetary"] = summary["AvgMonetary"].round(2)
    summary["ChurnRate"] = (summary["ChurnRate"] * 100).round(1).astype(str) + "%"
    st.dataframe(summary, use_container_width=True, hide_index=True)


def render_churn_page(df: pd.DataFrame) -> None:
    """Render churn analysis charts and model diagnostics."""
    bundle, metrics = load_local_artifacts()
    X, y = prepare_churn_dataset(df)
    probs = bundle.model.predict_proba(X)[:, 1]
    fpr, tpr, _ = roc_curve(y, probs)

    render_hero(
        "Churn Model Diagnostics",
        "Explain which factors are driving risk, compare churn across segments, and review model discrimination quality.",
        "Risk Intelligence",
    )

    top_left, top_right = st.columns([1.15, 1])
    with top_left:
        st.markdown('<div class="panel"><h3>SHAP Global Importance</h3></div>', unsafe_allow_html=True)
        st.image(str(PLOTS_DIR / "shap_feature_importance.png"), use_container_width=True)
    with top_right:
        st.markdown('<div class="panel"><h3>SHAP Beeswarm Summary</h3></div>', unsafe_allow_html=True)
        st.image(str(PLOTS_DIR / "shap_beeswarm.png"), use_container_width=True)

    lower_left, lower_right = st.columns(2)
    with lower_left:
        churn_by_segment = (
            df.assign(churned=(df["Recency"] > 90).astype(int)).groupby("segment")["churned"].mean().reset_index()
        )
        churn_chart = px.bar(
            churn_by_segment,
            x="segment",
            y="churned",
            color="segment",
            color_discrete_map=SEGMENT_COLORS,
            text=churn_by_segment["churned"].map(lambda value: f"{value:.1%}"),
        )
        churn_chart = style_plotly(churn_chart)
        churn_chart.update_traces(textposition="outside")
        churn_chart.update_yaxes(tickformat=".0%")
        st.markdown('<div class="panel"><h3>Churn Rate by Segment</h3></div>', unsafe_allow_html=True)
        st.plotly_chart(churn_chart, use_container_width=True)

    with lower_right:
        roc_fig = go.Figure()
        roc_fig.add_trace(
            go.Scatter(
                x=fpr,
                y=tpr,
                mode="lines",
                name=f"ROC Curve (AUC {metrics['auc_roc']:.3f})",
                line=dict(color="#0f766e", width=3),
            )
        )
        roc_fig.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                line=dict(dash="dash", color="#94a3b8"),
                name="Baseline",
            )
        )
        roc_fig = style_plotly(roc_fig)
        roc_fig.update_layout(xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
        st.markdown('<div class="panel"><h3>ROC Curve</h3></div>', unsafe_allow_html=True)
        st.plotly_chart(roc_fig, use_container_width=True)


def render_predict_page() -> None:
    """Render the live prediction form backed by the FastAPI endpoint."""
    render_hero(
        "Live Customer Risk Scoring",
        "Test a customer profile against the trained segmentation and churn pipeline, then turn the result into an intervention plan.",
        "Inference",
    )

    left, right = st.columns([1, 1.05])
    with left:
        st.markdown('<div class="panel"><h3>Input Customer Profile</h3></div>', unsafe_allow_html=True)
        with st.form("predict-form", clear_on_submit=False):
            recency = st.number_input("Recency (days)", min_value=0, value=30, step=1)
            frequency = st.number_input("Frequency (orders)", min_value=1, value=5, step=1)
            monetary = st.number_input("Monetary (£)", min_value=1.0, value=250.0, step=10.0)
            submitted = st.form_submit_button("Generate Risk Score")

    with right:
        st.markdown('<div class="prediction-card">', unsafe_allow_html=True)
        st.markdown('<div class="prediction-title">Prediction Output</div>', unsafe_allow_html=True)

        if "prediction_result" not in st.session_state:
            st.info("Submit a customer profile to see the segment assignment, churn score, and recommended actions.")
        elif "prediction_error" in st.session_state:
            st.error(st.session_state["prediction_error"])
        else:
            result = st.session_state["prediction_result"]
            m1, m2 = st.columns(2)
            with m1:
                st.metric("Segment", result["segment"])
            with m2:
                st.metric("Risk Level", result["risk_level"])
            st.metric("Churn Probability", f"{result['churn_probability']:.1%}")
            gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=result["churn_probability"] * 100,
                    number={"suffix": "%"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": "#0f766e"},
                        "steps": [
                            {"range": [0, 40], "color": "#dff7f1"},
                            {"range": [40, 70], "color": "#fde68a"},
                            {"range": [70, 100], "color": "#fecaca"},
                        ],
                    },
                    title={"text": "Churn Risk Gauge"},
                )
            )
            gauge = style_plotly(gauge)
            st.plotly_chart(gauge, use_container_width=True)
            st.markdown("**Recommended next actions**")
            for recommendation in result["recommendations"]:
                st.markdown(f'<div class="recommendation">{recommendation}</div>', unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)

    if submitted:
        try:
            st.session_state["prediction_result"] = fetch_prediction(int(recency), int(frequency), float(monetary))
            st.session_state.pop("prediction_error", None)
        except httpx.HTTPError as exc:
            st.session_state["prediction_error"] = (
                f"Could not reach the FastAPI backend at {API_URL}. Start the API service and try again. Details: {exc}"
            )
            st.session_state.pop("prediction_result", None)
        st.rerun()


def main() -> None:
    """Render the Streamlit multi-page dashboard."""
    st.set_page_config(page_title="Retention Intelligence Dashboard", layout="wide")
    inject_styles()

    st.sidebar.markdown("## Retention Intelligence")
    st.sidebar.caption("Portfolio-grade analytics app")
    page = st.sidebar.radio("Navigate", ["Overview", "Segmentation", "Churn Analysis", "Predict"])
    st.sidebar.markdown("---")
    st.sidebar.markdown("**Pages**")
    st.sidebar.caption("Overview for KPIs, Segmentation for clusters, Churn Analysis for diagnostics, Predict for live scoring.")
    st.sidebar.markdown(f"**API endpoint**\n\n`{API_URL}`")

    try:
        df = load_dashboard_data()
    except FileNotFoundError as exc:
        st.title("Retention Intelligence Dashboard")
        st.error(str(exc))
        st.code(
            "\n".join(
                [
                    "cd /Users/prabhavsharma/Desktop/ChurnMap/customer-segmentation",
                    "source .venv/bin/activate",
                    "export DYLD_LIBRARY_PATH=/opt/homebrew/opt/libomp/lib:$DYLD_LIBRARY_PATH",
                    "make train",
                ]
            ),
            language="bash",
        )
        st.stop()

    if page == "Overview":
        render_overview_page(df)
    elif page == "Segmentation":
        render_segmentation_page(df)
    elif page == "Churn Analysis":
        render_churn_page(df)
    else:
        render_predict_page()


if __name__ == "__main__":
    main()
