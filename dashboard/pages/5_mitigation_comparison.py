"""Tab 5: Mitigation Comparison -- technique comparison table and Pareto frontier."""

import streamlit as st
import pandas as pd
import plotly.express as px
import pickle
from pathlib import Path

ARTIFACTS = Path(__file__).parent.parent.parent / "models" / "phase4_mitigation.pkl"
FIGURES = Path(__file__).parent.parent.parent / "reports" / "figures"
INTERSECTIONAL = Path(__file__).parent.parent.parent / "models" / "phase5_intersectional.pkl"

st.header("Mitigation Technique Comparison")


@st.cache_data
def load_mitigation():
    with open(ARTIFACTS, "rb") as f:
        art = pickle.load(f)
    return art["comparison_df"]


@st.cache_data
def load_intersectional():
    if INTERSECTIONAL.exists():
        with open(INTERSECTIONAL, "rb") as f:
            return pickle.load(f)
    return None


comparison_df = load_mitigation()

# --- Comparison table ---
st.subheader("Full Comparison Table")
display_cols = [
    "Technique",
    "Accuracy",
    "Balanced Accuracy",
    "Disparate Impact",
    "Statistical Parity Diff",
    "Equal Opportunity Diff",
    "Average Odds Diff",
    "TPR (Unprivileged)",
    "TPR (Privileged)",
]
display_df = comparison_df[display_cols].copy()
display_df = display_df.set_index("Technique")
display_df = display_df.round(4)

st.dataframe(
    display_df.style.background_gradient(subset=["Accuracy"], cmap="Greens")
    .background_gradient(
        subset=["Statistical Parity Diff"], cmap="RdYlGn", vmin=-0.2, vmax=0.2
    )
    .background_gradient(
        subset=["Disparate Impact"], cmap="Greens", vmin=0, vmax=1
    ),
    use_container_width=True,
)

st.divider()

# --- Pareto frontier (Accuracy vs Fairness) ---
st.subheader("Accuracy vs. Fairness Tradeoff (Pareto Frontier)")

plot_df = comparison_df[["Technique", "Accuracy", "Statistical Parity Diff"]].copy()
plot_df["Abs SPD"] = plot_df["Statistical Parity Diff"].abs()
plot_df["Fairness (1 - |SPD|)"] = 1 - plot_df["Abs SPD"]

fig = px.scatter(
    plot_df,
    x="Fairness (1 - |SPD|)",
    y="Accuracy",
    text="Technique",
    title="Accuracy vs. Fairness Tradeoff",
    hover_data=["Statistical Parity Diff"],
)
fig.update_traces(textposition="top center", marker=dict(size=10))
fig.update_layout(xaxis_title="Fairness (1 - |SPD|)", yaxis_title="Accuracy")

# Highlight best technique (ROC)
best_idx = plot_df["Fairness (1 - |SPD|)"].idxmax()
fig.add_traces(
    px.scatter(
        plot_df.iloc[[best_idx]],
        x="Fairness (1 - |SPD|)",
        y="Accuracy",
    )
    .update_traces(marker=dict(size=16, color="red", symbol="star"))
    .data
)

st.plotly_chart(fig, use_container_width=True)

st.divider()

# --- Technique deep-dive ---
st.subheader("Technique Detail")
technique = st.selectbox("Explore Technique", comparison_df["Technique"].tolist())
selected = comparison_df[comparison_df["Technique"] == technique].iloc[0]

col1, col2, col3 = st.columns(3)
col1.metric("Accuracy", f"{selected['Accuracy']:.4f}")
col2.metric("Disparate Impact", f"{selected['Disparate Impact']:.4f}")
col3.metric("Stat. Parity Diff", f"{selected['Statistical Parity Diff']:.4f}")

col4, col5, col6 = st.columns(3)
col4.metric("Equal Opp. Diff", f"{selected['Equal Opportunity Diff']:.4f}")
col5.metric("TPR (Non-White)", f"{selected['TPR (Unprivileged)']:.4f}")
col6.metric("TPR (White)", f"{selected['TPR (Privileged)']:.4f}")

# --- Fairness verdict ---
di_pass = selected["Disparate Impact"] >= 0.8
spd_pass = abs(selected["Statistical Parity Diff"]) <= 0.1
eod_pass = abs(selected["Equal Opportunity Diff"]) <= 0.1

if di_pass and spd_pass and eod_pass:
    st.success(f"{technique}: All key fairness checks PASS")
elif di_pass or spd_pass or eod_pass:
    st.warning(f"{technique}: Some fairness checks pass, some fail")
else:
    st.error(f"{technique}: All key fairness checks FAIL")

st.divider()

# --- Intersectional analysis ---
st.subheader("Intersectional Analysis")
inter_img = FIGURES / "intersectional_metrics_heatmap.png"
if inter_img.exists():
    st.image(str(inter_img), use_container_width=True)
else:
    st.info("Intersectional heatmap not found.")

mitigation_img = FIGURES / "intersectional_mitigation_impact.png"
if mitigation_img.exists():
    st.image(str(mitigation_img), use_container_width=True)
else:
    st.info("Intersectional mitigation impact image not found.")
