"""Centralized fairness metric computation using AIF360 and Fairlearn."""

from aif360.metrics import BinaryLabelDatasetMetric, ClassificationMetric
from fairlearn.metrics import MetricFrame
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


def compute_data_metrics(dataset, unprivileged_groups, privileged_groups):
    """Compute data-level bias metrics before any model training."""
    metric = BinaryLabelDatasetMetric(
        dataset,
        unprivileged_groups=unprivileged_groups,
        privileged_groups=privileged_groups,
    )
    return {
        "Disparate Impact": metric.disparate_impact(),
        "Statistical Parity Diff": metric.statistical_parity_difference(),
        "Consistency (k=5)": metric.consistency(n_neighbors=5).mean(),
        "Smoothed EDF Diff": metric.smoothed_empirical_differential_fairness(),
    }


def compute_all_metrics(test_true, test_pred, unprivileged_groups, privileged_groups):
    """Compute comprehensive fairness metrics for a model's predictions."""
    cm = ClassificationMetric(
        test_true,
        test_pred,
        unprivileged_groups=unprivileged_groups,
        privileged_groups=privileged_groups,
    )

    return {
        # Performance
        "Accuracy": cm.accuracy(),
        "Balanced Accuracy": 0.5 * (cm.true_positive_rate() + cm.true_negative_rate()),
        # Group Fairness
        "Disparate Impact": cm.disparate_impact(),
        "Statistical Parity Diff": cm.statistical_parity_difference(),
        "Equal Opportunity Diff": cm.equal_opportunity_difference(),
        "Average Odds Diff": cm.average_odds_difference(),
        "Theil Index": cm.theil_index(),
        # Predictive Parity
        "Positive Predictive Parity": (
            cm.positive_predictive_value(privileged=False)
            - cm.positive_predictive_value(privileged=True)
        ),
        # Treatment Equality
        "FP/FN Ratio (Unpriv)": (
            cm.num_false_positives(privileged=False)
            / max(cm.num_false_negatives(privileged=False), 1)
        ),
        "FP/FN Ratio (Priv)": (
            cm.num_false_positives(privileged=True)
            / max(cm.num_false_negatives(privileged=True), 1)
        ),
        # Generalized Entropy
        "Between-Group Gen. Entropy": cm.between_group_generalized_entropy_index(),
        # Error rates by group
        "TPR (Unprivileged)": cm.true_positive_rate(privileged=False),
        "TPR (Privileged)": cm.true_positive_rate(privileged=True),
        "FPR (Unprivileged)": cm.false_positive_rate(privileged=False),
        "FPR (Privileged)": cm.false_positive_rate(privileged=True),
    }


def compute_fairlearn_metricframe(y_true, y_pred, sensitive_features):
    """Compute disaggregated metrics using Fairlearn MetricFrame."""
    metric_frame = MetricFrame(
        metrics={
            "accuracy": accuracy_score,
            "precision": precision_score,
            "recall": recall_score,
            "f1": f1_score,
        },
        y_true=y_true,
        y_pred=y_pred,
        sensitive_features=sensitive_features,
    )
    return metric_frame
