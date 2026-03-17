"""Tests for dashboard page files -- syntax and import validation."""

import pytest
import ast
from pathlib import Path

DASHBOARD_DIR = Path(__file__).parent.parent / "dashboard"


def get_page_files():
    """Get all dashboard page files."""
    pages = list((DASHBOARD_DIR / "pages").glob("*.py"))
    pages.append(DASHBOARD_DIR / "app.py")
    return pages


@pytest.mark.parametrize("page_file", get_page_files(), ids=lambda p: p.name)
def test_page_syntax(page_file):
    """Each dashboard page should have valid Python syntax."""
    source = page_file.read_text(encoding="utf-8")
    ast.parse(source)


def test_all_pages_exist():
    """All 6 dashboard pages + app.py should exist."""
    expected = [
        "app.py",
        "1_dataset_explorer.py",
        "2_model_performance.py",
        "3_bias_audit.py",
        "4_explainability.py",
        "5_mitigation_comparison.py",
        "6_model_card.py",
    ]
    for name in expected:
        if name == "app.py":
            path = DASHBOARD_DIR / name
        else:
            path = DASHBOARD_DIR / "pages" / name
        assert path.exists(), f"Missing: {name}"


def test_artifacts_exist():
    """All required pickle artifacts should exist."""
    models_dir = Path(__file__).parent.parent / "models"
    expected = [
        "phase2_artifacts.pkl",
        "phase3_explainability.pkl",
        "phase4_mitigation.pkl",
        "phase5_intersectional.pkl",
    ]
    for name in expected:
        assert (models_dir / name).exists(), f"Missing artifact: {name}"


def test_figures_exist():
    """Key report figures should exist."""
    figures_dir = Path(__file__).parent.parent / "reports" / "figures"
    key_figures = [
        "shap_beeswarm_xgb.png",
        "shap_bar_xgb.png",
        "confusion_matrices_by_race.png",
        "label_distribution_by_race.png",
        "pareto_frontier.png",
    ]
    for name in key_figures:
        assert (figures_dir / name).exists(), f"Missing figure: {name}"
