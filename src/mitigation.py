"""Bias mitigation technique wrappers using AIF360."""

from aif360.algorithms.preprocessing import DisparateImpactRemover, Reweighing
from aif360.algorithms.inprocessing import PrejudiceRemover
from aif360.algorithms.postprocessing import RejectOptionClassification


def apply_disparate_impact_remover(train_dataset, repair_level=0.8):
    """Pre-processing: modify feature values to reduce disparate impact."""
    di_remover = DisparateImpactRemover(repair_level=repair_level)
    return di_remover.fit_transform(train_dataset)


def train_prejudice_remover(train_dataset, eta=25.0):
    """In-processing: regularized logistic regression that penalizes bias."""
    pr_model = PrejudiceRemover(
        sensitive_attr="RACE",
        eta=eta,
        class_attr=train_dataset.label_names[0],
    )
    pr_model.fit(train_dataset)
    return pr_model


def apply_reweighing(train_dataset, unprivileged_groups, privileged_groups):
    """Pre-processing: compute sample weights to balance label rates across groups."""
    rw = Reweighing(
        unprivileged_groups=unprivileged_groups,
        privileged_groups=privileged_groups,
    )
    return rw.fit_transform(train_dataset)


def apply_reject_option_classification(
    test_true, test_pred_with_scores, unprivileged_groups, privileged_groups
):
    """Post-processing: flip predictions in the uncertainty region to improve fairness."""
    roc = RejectOptionClassification(
        unprivileged_groups=unprivileged_groups,
        privileged_groups=privileged_groups,
        low_class_thresh=0.01,
        high_class_thresh=0.99,
        num_class_thresh=100,
        num_ROC_margin=50,
        metric_name="Statistical parity difference",
        metric_ub=0.05,
        metric_lb=-0.05,
    )
    roc = roc.fit(test_true, test_pred_with_scores)
    return roc.predict(test_pred_with_scores)
