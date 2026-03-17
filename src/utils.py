"""Plotting helpers and formatting utilities."""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np


def plot_label_distribution_by_race(df, save_path=None):
    """Plot label distribution split by race."""
    ct = pd.crosstab(df["RACE"], df["label"], normalize="index")
    ct.index = ["Non-White", "White"]
    ct.columns = ["Low Utilization", "High Utilization"]
    ax = ct.plot.bar(figsize=(8, 5), rot=0)
    ax.set_title("Label Distribution by Race")
    ax.set_ylabel("Proportion")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    return ax


def plot_feature_by_race(df, feature, save_path=None):
    """Plot overlapping histograms of a feature split by race."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for race_val, label in [(0.0, "Non-White"), (1.0, "White")]:
        subset = df[df["RACE"] == race_val][feature]
        ax.hist(subset, bins=30, alpha=0.5, label=label, density=True)
    ax.set_title(f"Distribution of {feature} by Race")
    ax.set_xlabel(feature)
    ax.set_ylabel("Density")
    ax.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_correlation_heatmap(df, save_path=None):
    """Plot correlation heatmap for all numeric features."""
    corr = df.select_dtypes(include=[np.number]).corr()
    fig, ax = plt.subplots(figsize=(14, 10))
    sns.heatmap(corr, annot=False, cmap="RdBu_r", center=0, ax=ax)
    ax.set_title("Feature Correlation Heatmap")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def format_metrics_table(metrics_dict):
    """Format a metrics dictionary into a styled DataFrame."""
    df = pd.DataFrame([metrics_dict]).T
    df.columns = ["Value"]
    df["Value"] = df["Value"].round(4)
    return df


def fairness_traffic_light(value, threshold=0.1):
    """Return pass/fail status for a fairness metric."""
    if abs(value) <= threshold:
        return "PASS"
    return "FAIL"
