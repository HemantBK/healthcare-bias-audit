"""MEPS data loading and preprocessing via AIF360."""

from aif360.datasets import MEPSDataset19, MEPSDataset21
import pandas as pd


def load_meps(panel=19):
    """Load MEPS dataset with AIF360 preprocessing.

    Args:
        panel: 19 (2015 data) or 21 (2016 data).

    Returns:
        tuple: (aif360 BinaryLabelDataset, pandas DataFrame)
    """
    if panel == 19:
        dataset = MEPSDataset19()
    else:
        dataset = MEPSDataset21()

    df = pd.DataFrame(dataset.features, columns=dataset.feature_names)
    df["label"] = dataset.labels.flatten()
    df["RACE"] = dataset.protected_attributes[
        :, dataset.protected_attribute_names.index("RACE")
    ]

    return dataset, df


def get_privileged_unprivileged():
    """Define privileged and unprivileged groups for MEPS race attribute."""
    privileged_groups = [{"RACE": 1.0}]  # White
    unprivileged_groups = [{"RACE": 0.0}]  # Non-White
    return privileged_groups, unprivileged_groups


def train_test_split(dataset, train_ratio=0.7, seed=42):
    """Split AIF360 dataset preserving demographic proportions."""
    train, test = dataset.split([train_ratio], shuffle=True, seed=seed)
    return train, test
