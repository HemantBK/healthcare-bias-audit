"""Tab 6: Model Card — rendered model documentation."""

import streamlit as st
from pathlib import Path

st.header("Model Card")

model_card_path = Path(__file__).parent.parent.parent / "model-card.md"
if model_card_path.exists():
    st.markdown(model_card_path.read_text())
else:
    st.warning("model-card.md not found. It will be created during Phase 7.")
