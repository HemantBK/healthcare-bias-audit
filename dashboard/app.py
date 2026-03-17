"""Main Streamlit app for the Healthcare Bias Audit Dashboard."""

import streamlit as st

st.set_page_config(
    page_title="Healthcare Bias Audit Dashboard",
    page_icon="🏥",
    layout="wide",
)

st.title("Healthcare Utilization Bias Audit Dashboard")
st.markdown(
    """
This dashboard audits a healthcare utilization prediction model for
demographic bias using the MEPS dataset. It covers data-level bias,
model-level fairness metrics, explainability (SHAP & LIME), and
mitigation technique comparison.

**Navigate using the sidebar pages.**
"""
)

# Sidebar -- global controls
with st.sidebar:
    st.header("Configuration")
    model_choice = st.selectbox(
        "Select Model",
        ["XGBoost", "Gradient Boosting", "Logistic Regression"],
    )
    protected_attr = st.selectbox(
        "Protected Attribute",
        ["RACE", "SEX", "RACE x SEX (Intersectional)"],
    )
    fairness_threshold = st.slider(
        "Fairness Threshold", 0.01, 0.20, 0.10, 0.01
    )

st.info("Select a page from the sidebar to begin exploring.")
