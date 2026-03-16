"""Tests for build_models module."""

from typing import Tuple

import numpy as np
import pytest
from sklearn.datasets import make_classification

from src.build_models import build_models


@pytest.fixture
def synthetic_data() -> Tuple[np.ndarray, np.ndarray, list[str]]:
    """Create small synthetic dataset for testing."""
    X, y = make_classification(
        n_samples=100,
        n_features=8,
        n_informative=5,
        n_classes=2,
        random_state=42,
    )
    feature_names = [
        "age",
        "bp",
        "chol",
        "glucose",
        "bmi",
        "smoker",
        "activity",
        "family",
    ]
    return X, y, feature_names


def test_build_models_returns_models_and_metrics(
    synthetic_data: Tuple[np.ndarray, np.ndarray, list[str]],
) -> None:
    """Assert build_models returns fitted models and metrics dicts."""
    X, y, feature_names = synthetic_data
    models, metrics = build_models(X, y, feature_names)

    assert isinstance(models, dict)
    assert isinstance(metrics, dict)
    assert len(models) == len(metrics)


def test_build_models_metrics_have_expected_keys(
    synthetic_data: Tuple[np.ndarray, np.ndarray, list[str]],
) -> None:
    """Assert each model's metrics dict has expected keys."""
    X, y, feature_names = synthetic_data
    _, metrics = build_models(X, y, feature_names)

    expected_keys = {"accuracy", "precision", "recall", "f1", "roc_auc"}
    for name, model_metrics in metrics.items():
        assert expected_keys <= set(model_metrics.keys()), f"Missing keys for {name}"


def test_build_models_trains_and_predicts(
    synthetic_data: Tuple[np.ndarray, np.ndarray, list[str]],
) -> None:
    """Assert all models train and can predict without error."""
    X, y, feature_names = synthetic_data
    models, _ = build_models(X, y, feature_names)

    for name, model in models.items():
        preds = model.predict(X[:5])
        assert len(preds) == 5
        assert preds.dtype in (np.int32, np.int64, np.float64)
