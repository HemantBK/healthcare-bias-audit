"""Tests for data loading module."""

import pytest
import numpy as np
import pandas as pd


@pytest.fixture(scope="module")
def meps_data():
    """Load MEPS data once for all tests in this module."""
    from src.data_loader import load_meps, get_privileged_unprivileged, train_test_split

    dataset, df = load_meps(panel=19)
    priv, unpriv = get_privileged_unprivileged()
    train, test = train_test_split(dataset)
    return {
        "dataset": dataset,
        "df": df,
        "priv": priv,
        "unpriv": unpriv,
        "train": train,
        "test": test,
    }


def test_dataset_not_empty(meps_data):
    """Dataset should have records."""
    assert meps_data["dataset"].features.shape[0] > 0


def test_dataframe_has_expected_columns(meps_data):
    """DataFrame should contain label and RACE columns."""
    df = meps_data["df"]
    assert "label" in df.columns
    assert "RACE" in df.columns


def test_race_values_binary(meps_data):
    """RACE should only contain 0.0 and 1.0."""
    unique_races = set(meps_data["df"]["RACE"].unique())
    assert unique_races == {0.0, 1.0}


def test_label_values_binary(meps_data):
    """Labels should be binary (0 or 1)."""
    unique_labels = set(meps_data["df"]["label"].unique())
    assert unique_labels.issubset({0.0, 1.0})


def test_train_test_split_sizes(meps_data):
    """Train + test should equal total dataset size."""
    total = meps_data["dataset"].features.shape[0]
    train_size = meps_data["train"].features.shape[0]
    test_size = meps_data["test"].features.shape[0]
    assert train_size + test_size == total


def test_train_test_split_ratio(meps_data):
    """Train should be approximately 70% of the data."""
    total = meps_data["dataset"].features.shape[0]
    train_size = meps_data["train"].features.shape[0]
    ratio = train_size / total
    assert 0.65 <= ratio <= 0.75


def test_privileged_groups_format(meps_data):
    """Privileged groups should be a list of dicts with RACE key."""
    priv = meps_data["priv"]
    assert isinstance(priv, list)
    assert len(priv) == 1
    assert "RACE" in priv[0]
    assert priv[0]["RACE"] == 1.0


def test_unprivileged_groups_format(meps_data):
    """Unprivileged groups should reference Non-White."""
    unpriv = meps_data["unpriv"]
    assert isinstance(unpriv, list)
    assert len(unpriv) == 1
    assert unpriv[0]["RACE"] == 0.0


def test_feature_count(meps_data):
    """Dataset should have 138 features."""
    assert meps_data["dataset"].features.shape[1] == 138


def test_label_name(meps_data):
    """Label name should be UTILIZATION."""
    assert meps_data["dataset"].label_names == ["UTILIZATION"]
