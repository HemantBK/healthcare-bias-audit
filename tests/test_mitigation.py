"""Tests for mitigation artifacts and results."""

import pytest
import pickle
from pathlib import Path

ARTIFACTS = Path(__file__).parent.parent / "models" / "phase4_mitigation.pkl"


@pytest.fixture(scope="module")
def mitigation():
    """Load phase 4 mitigation artifacts."""
    with open(ARTIFACTS, "rb") as f:
        return pickle.load(f)


def test_comparison_df_not_empty(mitigation):
    """Comparison DataFrame should have rows."""
    assert len(mitigation["comparison_df"]) > 0


def test_comparison_df_has_technique_column(mitigation):
    """Comparison table should have a Technique column."""
    assert "Technique" in mitigation["comparison_df"].columns


def test_roc_passes_fairness(mitigation):
    """Reject Option Classification should pass key fairness thresholds."""
    df = mitigation["comparison_df"]
    roc = df[df["Technique"] == "Reject Option (XGBoost)"].iloc[0]
    assert roc["Disparate Impact"] >= 0.8, "ROC should pass DI threshold"
    assert abs(roc["Statistical Parity Diff"]) <= 0.1, "ROC should pass SPD threshold"
    assert abs(roc["Equal Opportunity Diff"]) <= 0.1, "ROC should pass EOD threshold"


def test_roc_accuracy_reasonable(mitigation):
    """ROC accuracy should still be above 0.75."""
    df = mitigation["comparison_df"]
    roc = df[df["Technique"] == "Reject Option (XGBoost)"].iloc[0]
    assert roc["Accuracy"] >= 0.75


def test_baseline_present(mitigation):
    """Baseline XGBoost should be in the comparison."""
    df = mitigation["comparison_df"]
    baselines = df[df["Technique"].str.contains("Baseline")]
    assert len(baselines) >= 1


def test_multiple_techniques(mitigation):
    """Should have evaluated multiple mitigation techniques."""
    df = mitigation["comparison_df"]
    assert len(df) >= 10, "Should have at least 10 configurations"
