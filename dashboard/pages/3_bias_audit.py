"""Tab 3: Bias Audit Report -- traffic-light fairness checks."""

import streamlit as st
import pandas as pd
import pickle
from pathlib import Path

ARTIFACTS = Path(__file__).parent.parent.parent / "models" / "phase2_artifacts.pkl"

st.header("Bias Audit Report")


@st.cache_data
def load_metrics():
    with open(ARTIFACTS, "rb") as f:
        art = pickle.load(f)
    return art["all_metrics"]


all_metrics = load_metrics()
model_names = list(all_metrics.keys())
model_choice = st.selectbox("Select Model", model_names, index=2)
threshold = st.slider("Fairness Threshold", 0.01, 0.20, 0.10, 0.01)

metrics = all_metrics[model_choice]

st.divider()

# --- Traffic light fairness checks ---
st.subheader("Fairness Check Results")

fairness_checks = [
    ("Disparate Impact", metrics["Disparate Impact"], "ratio", 0.8),
    ("Statistical Parity Diff", metrics["Statistical Parity Diff"], "diff", threshold),
    ("Equal Opportunity Diff", metrics["Equal Opportunity Diff"], "diff", threshold),
    ("Average Odds Diff", metrics["Average Odds Diff"], "diff", threshold),
    ("Positive Predictive Parity", metrics["Positive Predictive Parity"], "diff", threshold),
]

pass_count = 0
for metric_name, value, check_type, thresh in fairness_checks:
    col1, col2, col3 = st.columns([3, 1, 1])
    with col1:
        st.markdown(f"**{metric_name}**")
    with col2:
        st.write(f"{value:.4f}")
    with col3:
        if check_type == "ratio":
            passed = value >= thresh
        else:
            passed = abs(value) <= thresh
        if passed:
            st.success("PASS")
            pass_count += 1
        else:
            st.error("FAIL")

st.divider()

# --- Summary ---
total = len(fairness_checks)
st.subheader("Summary")
if pass_count == total:
    st.success(f"All {total} fairness checks passed for {model_choice}.")
elif pass_count == 0:
    st.error(f"All {total} fairness checks FAILED for {model_choice}.")
else:
    st.warning(f"{pass_count}/{total} fairness checks passed for {model_choice}.")

st.divider()

# --- Detailed metrics table ---
st.subheader("Full Metrics Detail")
detail_rows = []
for name, value in metrics.items():
    detail_rows.append({"Metric": name, "Value": round(value, 4)})
detail_df = pd.DataFrame(detail_rows)
st.dataframe(detail_df, use_container_width=True, hide_index=True)

st.divider()

# --- Group error rates ---
st.subheader("Error Rates by Group")
col1, col2 = st.columns(2)
with col1:
    st.markdown("**Non-White**")
    st.metric("True Positive Rate", f"{metrics['TPR (Unprivileged)']:.4f}")
    st.metric("False Positive Rate", f"{metrics['FPR (Unprivileged)']:.4f}")
    st.metric("FP/FN Ratio", f"{metrics['FP/FN Ratio (Unpriv)']:.4f}")
with col2:
    st.markdown("**White**")
    st.metric("True Positive Rate", f"{metrics['TPR (Privileged)']:.4f}")
    st.metric("False Positive Rate", f"{metrics['FPR (Privileged)']:.4f}")
    st.metric("FP/FN Ratio", f"{metrics['FP/FN Ratio (Priv)']:.4f}")
