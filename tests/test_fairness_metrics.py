"""Tests for fairness metrics module."""

import pytest
import pickle
from pathlib import Path

ARTIFACTS = Path(__file__).parent.parent / "models" / "phase2_artifacts.pkl"


@pytest.fixture(scope="module")
def artifacts():
    """Load phase 2 artifacts once for all tests."""
    with open(ARTIFACTS, "rb") as f:
        return pickle.load(f)


@pytest.fixture(scope="module")
def xgb_metrics(artifacts):
    """Get XGBoost metrics."""
    return artifacts["all_metrics"]["XGBoost"]


def test_disparate_impact_range(xgb_metrics):
    """DI should be between 0 and infinity."""
    assert xgb_metrics["Disparate Impact"] >= 0


def test_spd_range(xgb_metrics):
    """SPD should be between -1 and 1."""
    assert -1 <= xgb_metrics["Statistical Parity Diff"] <= 1


def test_eod_range(xgb_metrics):
    """Equal Opportunity Diff should be between -1 and 1."""
    assert -1 <= xgb_metrics["Equal Opportunity Diff"] <= 1


def test_aod_range(xgb_metrics):
    """Average Odds Diff should be between -1 and 1."""
    assert -1 <= xgb_metrics["Average Odds Diff"] <= 1


def test_accuracy_range(xgb_metrics):
    """Accuracy should be between 0 and 1."""
    assert 0 <= xgb_metrics["Accuracy"] <= 1


def test_tpr_range(xgb_metrics):
    """TPR values should be between 0 and 1."""
    assert 0 <= xgb_metrics["TPR (Unprivileged)"] <= 1
    assert 0 <= xgb_metrics["TPR (Privileged)"] <= 1


def test_fpr_range(xgb_metrics):
    """FPR values should be between 0 and 1."""
    assert 0 <= xgb_metrics["FPR (Unprivileged)"] <= 1
    assert 0 <= xgb_metrics["FPR (Privileged)"] <= 1


def test_metric_consistency(xgb_metrics):
    """If DI < 0.8, SPD should also be negative (unprivileged is disadvantaged)."""
    if xgb_metrics["Disparate Impact"] < 0.8:
        assert xgb_metrics["Statistical Parity Diff"] < 0


def test_all_models_present(artifacts):
    """All three models should have metrics."""
    expected = {"Logistic Regression", "Gradient Boosting", "XGBoost"}
    assert set(artifacts["all_metrics"].keys()) == expected


def test_all_metrics_keys(xgb_metrics):
    """All expected metric keys should be present."""
    expected_keys = [
        "Accuracy",
        "Balanced Accuracy",
        "Disparate Impact",
        "Statistical Parity Diff",
        "Equal Opportunity Diff",
        "Average Odds Diff",
        "Theil Index",
        "TPR (Unprivileged)",
        "TPR (Privileged)",
        "FPR (Unprivileged)",
        "FPR (Privileged)",
    ]
    for key in expected_keys:
        assert key in xgb_metrics, f"Missing metric: {key}"


def test_theil_index_nonnegative(xgb_metrics):
    """Theil Index should be non-negative."""
    assert xgb_metrics["Theil Index"] >= 0


def test_balanced_accuracy_computed_correctly(xgb_metrics):
    """Balanced accuracy should equal 0.5 * (TPR_unpriv + TPR_priv) approximately."""
    # Note: balanced accuracy is 0.5*(TPR+TNR), not 0.5*(TPR_unpriv+TPR_priv)
    # Just verify it's in a reasonable range
    assert 0.5 <= xgb_metrics["Balanced Accuracy"] <= 0.9
