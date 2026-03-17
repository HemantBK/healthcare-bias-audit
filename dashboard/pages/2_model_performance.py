"""Tab 2: Model Performance -- disaggregated metrics and confusion matrices."""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import pickle
from pathlib import Path

ARTIFACTS = Path(__file__).parent.parent.parent / "models" / "phase2_artifacts.pkl"
FIGURES = Path(__file__).parent.parent.parent / "reports" / "figures"

st.header("Model Performance (Disaggregated)")


@st.cache_data
def load_artifacts():
    with open(ARTIFACTS, "rb") as f:
        art = pickle.load(f)
    return art


art = load_artifacts()
model_names = list(art["trained_models"].keys())
all_metrics = art["all_metrics"]

# --- Model selector ---
model_choice = st.selectbox("Select Model", model_names, index=2)  # XGBoost default

metrics = all_metrics[model_choice]

# --- Key performance metrics ---
st.subheader("Overall Performance")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Accuracy", f"{metrics['Accuracy']:.4f}")
col2.metric("Balanced Accuracy", f"{metrics['Balanced Accuracy']:.4f}")
col3.metric("TPR (Non-White)", f"{metrics['TPR (Unprivileged)']:.4f}")
col4.metric("TPR (White)", f"{metrics['TPR (Privileged)']:.4f}")

st.divider()

# --- Model comparison table ---
st.subheader("All Models Comparison")
comparison_rows = []
for name, m in all_metrics.items():
    comparison_rows.append(
        {
            "Model": name,
            "Accuracy": round(m["Accuracy"], 4),
            "Balanced Acc": round(m["Balanced Accuracy"], 4),
            "Disparate Impact": round(m["Disparate Impact"], 4),
            "Stat. Parity Diff": round(m["Statistical Parity Diff"], 4),
            "Equal Opp. Diff": round(m["Equal Opportunity Diff"], 4),
            "Avg Odds Diff": round(m["Average Odds Diff"], 4),
        }
    )
comp_df = pd.DataFrame(comparison_rows)
st.dataframe(comp_df, use_container_width=True, hide_index=True)

st.divider()

# --- Disaggregated metrics bar chart ---
st.subheader("Disaggregated Metrics by Race")
disagg_data = []
for name, m in all_metrics.items():
    disagg_data.append({"Model": name, "Group": "Non-White", "TPR": m["TPR (Unprivileged)"], "FPR": m["FPR (Unprivileged)"]})
    disagg_data.append({"Model": name, "Group": "White", "TPR": m["TPR (Privileged)"], "FPR": m["FPR (Privileged)"]})

disagg_df = pd.DataFrame(disagg_data)

fig_tpr = px.bar(
    disagg_df,
    x="Model",
    y="TPR",
    color="Group",
    barmode="group",
    title="True Positive Rate by Race",
    color_discrete_map={"White": "#636EFA", "Non-White": "#EF553B"},
)
st.plotly_chart(fig_tpr, use_container_width=True)

fig_fpr = px.bar(
    disagg_df,
    x="Model",
    y="FPR",
    color="Group",
    barmode="group",
    title="False Positive Rate by Race",
    color_discrete_map={"White": "#636EFA", "Non-White": "#EF553B"},
)
st.plotly_chart(fig_fpr, use_container_width=True)

st.divider()

# --- Confusion matrices ---
st.subheader("Confusion Matrices by Race")
cm_img = FIGURES / "confusion_matrices_by_race.png"
if cm_img.exists():
    st.image(str(cm_img), use_container_width=True)
else:
    st.info("Confusion matrix image not found.")

# --- Fairlearn by group ---
st.subheader("Fairlearn MetricFrame by Group")
fl_img = FIGURES / "fairlearn_by_group.png"
if fl_img.exists():
    st.image(str(fl_img), use_container_width=True)
else:
    st.info("Fairlearn by-group image not found.")
