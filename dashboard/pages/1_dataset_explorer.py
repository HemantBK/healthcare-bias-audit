"""Tab 1: Dataset Explorer -- EDA and data-level bias metrics."""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import pickle
from pathlib import Path

ARTIFACTS = Path(__file__).parent.parent.parent / "models" / "phase2_artifacts.pkl"
FIGURES = Path(__file__).parent.parent.parent / "reports" / "figures"

st.header("Dataset Explorer")


@st.cache_data
def load_data():
    with open(ARTIFACTS, "rb") as f:
        art = pickle.load(f)
    train = art["train"]
    test = art["test"]
    # Combine train + test into a single DataFrame for EDA
    features = np.vstack([train.features, test.features])
    labels = np.vstack([train.labels, test.labels]).ravel()
    feature_names = train.feature_names
    df = pd.DataFrame(features, columns=feature_names)
    df["label"] = labels
    df["race_label"] = df["RACE"].map({1.0: "White", 0.0: "Non-White"})
    return df, feature_names, art["privileged_groups"], art["unprivileged_groups"]


df, feature_names, priv, unpriv = load_data()

# --- Key metrics ---
st.subheader("Dataset Overview")
col1, col2, col3, col4 = st.columns(4)
overall_rate = df["label"].mean()
nonwhite_rate = df[df["RACE"] == 0.0]["label"].mean()
white_rate = df[df["RACE"] == 1.0]["label"].mean()

col1.metric("Total Records", f"{len(df):,}")
col2.metric("Positive Rate (Overall)", f"{overall_rate:.1%}")
col3.metric("Non-White Positive Rate", f"{nonwhite_rate:.1%}")
col4.metric("White Positive Rate", f"{white_rate:.1%}")

st.markdown(
    f"**Racial disparity ratio:** {white_rate / nonwhite_rate:.2f}x "
    f"(White positive rate is {white_rate / nonwhite_rate:.2f} times the Non-White rate)"
)

st.divider()

# --- Interactive distribution plots ---
st.subheader("Feature Distributions by Race")
numeric_features = [f for f in feature_names if df[f].nunique() > 2]
feature = st.selectbox("Select Feature to Explore", numeric_features)

fig = px.histogram(
    df,
    x=feature,
    color="race_label",
    barmode="overlay",
    opacity=0.7,
    title=f"Distribution of {feature} by Race",
    color_discrete_map={"White": "#636EFA", "Non-White": "#EF553B"},
)
fig.update_layout(xaxis_title=feature, yaxis_title="Count")
st.plotly_chart(fig, use_container_width=True)

st.divider()

# --- Label distribution by race ---
st.subheader("Label Distribution by Race")
label_img = FIGURES / "label_distribution_by_race.png"
if label_img.exists():
    st.image(str(label_img), use_container_width=True)
else:
    ct = pd.crosstab(df["race_label"], df["label"], normalize="index")
    ct.columns = ["Low Utilization", "High Utilization"]
    fig2 = px.bar(
        ct.reset_index(),
        x="race_label",
        y=["Low Utilization", "High Utilization"],
        barmode="group",
        title="Label Distribution by Race",
    )
    st.plotly_chart(fig2, use_container_width=True)

st.divider()

# --- Data-level bias metrics ---
st.subheader("Data-Level Bias Metrics (Pre-Model)")

from aif360.datasets import MEPSDataset19
from aif360.metrics import BinaryLabelDatasetMetric

@st.cache_data
def compute_data_bias():
    with open(ARTIFACTS, "rb") as f:
        art = pickle.load(f)
    # Use full dataset (train)
    full_ds = art["train"]
    metric = BinaryLabelDatasetMetric(
        full_ds,
        unprivileged_groups=art["unprivileged_groups"],
        privileged_groups=art["privileged_groups"],
    )
    return {
        "Disparate Impact": metric.disparate_impact(),
        "Statistical Parity Difference": metric.statistical_parity_difference(),
        "Consistency (k=5)": metric.consistency(n_neighbors=5).mean(),
    }


bias_metrics = compute_data_bias()
threshold = st.session_state.get("fairness_threshold", 0.10)

metrics_rows = []
for name, value in bias_metrics.items():
    if name == "Disparate Impact":
        status = "PASS" if value >= 0.8 else "FAIL"
    else:
        status = "PASS" if abs(value) <= threshold else "FAIL"
    metrics_rows.append({"Metric": name, "Value": round(value, 4), "Status": status})

metrics_df = pd.DataFrame(metrics_rows)
st.dataframe(metrics_df, use_container_width=True, hide_index=True)

st.divider()

# --- Correlation heatmap ---
st.subheader("Feature Correlation Heatmap")
heatmap_img = FIGURES / "correlation_heatmap.png"
if heatmap_img.exists():
    st.image(str(heatmap_img), use_container_width=True)
else:
    st.info("Correlation heatmap image not found.")
