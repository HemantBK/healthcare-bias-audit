"""Tab 4: Explainability -- SHAP and LIME visualizations."""

import streamlit as st
from pathlib import Path

FIGURES = Path(__file__).parent.parent.parent / "reports" / "figures"

st.header("Model Explainability")

tab_shap, tab_lime = st.tabs(["SHAP (Global)", "LIME (Individual)"])

with tab_shap:
    st.subheader("Global Feature Importance (SHAP Beeswarm)")
    beeswarm = FIGURES / "shap_beeswarm_xgb.png"
    if beeswarm.exists():
        st.image(str(beeswarm), use_container_width=True)
    else:
        st.info("SHAP beeswarm plot not found.")

    st.divider()

    st.subheader("SHAP Bar Plot (Top Features)")
    bar_img = FIGURES / "shap_bar_xgb.png"
    if bar_img.exists():
        st.image(str(bar_img), use_container_width=True)
    else:
        st.info("SHAP bar plot not found.")

    st.divider()

    st.subheader("Feature Importance by Race")
    race_img = FIGURES / "shap_by_race.png"
    if race_img.exists():
        st.image(str(race_img), use_container_width=True)
    else:
        st.info("SHAP by race image not found.")

    st.divider()

    st.subheader("SHAP Dependence: RACE Feature")
    dep_race = FIGURES / "shap_dependence_race.png"
    if dep_race.exists():
        st.image(str(dep_race), use_container_width=True)
    else:
        st.info("SHAP dependence (RACE) not found.")

    st.subheader("SHAP Dependence: Proxy Features")
    dep_proxy = FIGURES / "shap_dependence_proxies.png"
    if dep_proxy.exists():
        st.image(str(dep_proxy), use_container_width=True)
    else:
        st.info("SHAP dependence (proxies) not found.")

with tab_lime:
    st.subheader("LIME Explanations for Misclassified Patients")

    st.markdown("**False Negative: Non-White Patient**")
    lime_nw = FIGURES / "lime_false_negative_nonwhite.png"
    if lime_nw.exists():
        st.image(str(lime_nw), use_container_width=True)
    else:
        st.info("LIME false negative (Non-White) image not found.")

    st.divider()

    st.markdown("**False Negative: White Patient**")
    lime_w = FIGURES / "lime_false_negative_white.png"
    if lime_w.exists():
        st.image(str(lime_w), use_container_width=True)
    else:
        st.info("LIME false negative (White) image not found.")

    st.divider()

    st.subheader("SHAP vs LIME Comparison")
    comparison = FIGURES / "shap_vs_lime_comparison.png"
    if comparison.exists():
        st.image(str(comparison), use_container_width=True)
    else:
        st.info("SHAP vs LIME comparison not found.")
