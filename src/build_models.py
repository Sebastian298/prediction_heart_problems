"""Model building and evaluation for heart disease prediction."""

from typing import Any, Tuple

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC


def build_models(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[dict[str, Any], dict[str, dict[str, float]]]:
    """
    Train and compare multiple classification algorithms for heart disease prediction.

    Args:
        X: Feature matrix.
        y: Target vector (0 = healthy, 1 = at-risk).
        feature_names: List of feature names for interpretation.
        test_size: Fraction of data for test set (default 0.2).
        random_state: Random seed for reproducibility.

    Returns:
        Tuple of (models_dict, metrics_dict). models_dict maps model names to
        fitted estimators. metrics_dict maps model names to dicts of metrics
        (accuracy, precision, recall, f1, roc_auc).
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=random_state
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, random_state=random_state
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100, random_state=random_state
        ),
        "SVM": SVC(kernel="rbf", random_state=random_state, probability=True),
    }

    fitted_models: dict[str, Any] = {}
    metrics: dict[str, dict[str, float]] = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        fitted_models[name] = model

        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

        model_metrics = {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "precision": float(precision_score(y_test, y_pred, zero_division=0)),
            "recall": float(recall_score(y_test, y_pred, zero_division=0)),
            "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        }
        if y_proba is not None:
            try:
                model_metrics["roc_auc"] = float(roc_auc_score(y_test, y_proba))
            except ValueError:
                model_metrics["roc_auc"] = 0.0
        else:
            model_metrics["roc_auc"] = 0.0

        metrics[name] = model_metrics

        print(f"\n{name}:")
        print(f"  Accuracy:  {model_metrics['accuracy']:.4f}")
        print(f"  Precision: {model_metrics['precision']:.4f}")
        print(f"  Recall:    {model_metrics['recall']:.4f}")
        print(f"  F1:        {model_metrics['f1']:.4f}")
        print(f"  ROC-AUC:   {model_metrics['roc_auc']:.4f}")

    return fitted_models, metrics
