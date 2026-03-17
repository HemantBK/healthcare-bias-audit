"""Tests for explainability artifacts."""

import pytest
import pickle
from pathlib import Path

ARTIFACTS = Path(__file__).parent.parent / "models" / "phase3_explainability.pkl"


@pytest.fixture(scope="module")
def explainability():
    """Load phase 3 explainability artifacts."""
    with open(ARTIFACTS, "rb") as f:
        return pickle.load(f)


def test_shap_values_exist(explainability):
    """SHAP values should be present."""
    assert explainability["shap_values_xgb"] is not None


def test_feature_names_exist(explainability):
    """Feature names should be a non-empty list."""
    assert len(explainability["feature_names"]) > 0


def test_race_mask_exists(explainability):
    """Race mask should be present for group slicing."""
    assert explainability["race_mask"] is not None


def test_false_negatives_identified(explainability):
    """False negatives should be identified for both groups."""
    assert "nonwhite_false_negatives" in explainability
    assert "white_false_negatives" in explainability
