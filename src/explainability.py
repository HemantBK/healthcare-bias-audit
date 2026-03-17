"""SHAP and LIME explainability wrapper functions."""

import shap
from lime.lime_tabular import LimeTabularExplainer


def compute_shap_values(model, X_train, X_test, feature_names):
    """Compute SHAP values using TreeExplainer for tree-based models."""
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X_test)
    shap_values.feature_names = feature_names
    return explainer, shap_values


def compute_shap_values_linear(model, X_train, X_test, feature_names):
    """Compute SHAP values using LinearExplainer for linear models."""
    explainer = shap.LinearExplainer(model, X_train)
    shap_values = explainer(X_test)
    shap_values.feature_names = feature_names
    return explainer, shap_values


def create_lime_explainer(train_features, feature_names):
    """Create a LIME explainer for tabular data."""
    return LimeTabularExplainer(
        training_data=train_features,
        feature_names=feature_names,
        class_names=["Low Utilization", "High Utilization"],
        mode="classification",
        random_state=42,
    )


def explain_patient(lime_explainer, patient_features, predict_fn, num_features=10):
    """Generate a LIME explanation for a single patient."""
    return lime_explainer.explain_instance(
        data_row=patient_features,
        predict_fn=predict_fn,
        num_features=num_features,
        num_samples=5000,
    )
