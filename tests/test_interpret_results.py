"""Tests for interpret_results module."""

from typing import Tuple

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier

from src.interpret_results import interpret_results


@pytest.fixture
def fitted_models_and_features() -> Tuple[dict, list[str]]:
    """Create fitted tree-based models for interpretation testing."""
    X, y = make_classification(
        n_samples=50,
        n_features=5,
        n_informative=3,
        n_classes=2,
        random_state=42,
    )
    feature_names = ["feat_a", "feat_b", "feat_c", "feat_d", "feat_e"]

    rf = RandomForestClassifier(n_estimators=10, random_state=42)
    rf.fit(X, y)

    models = {"Random Forest": rf}
    return models, feature_names


def test_interpret_results_returns_non_empty_ranking(
    fitted_models_and_features: Tuple[dict, list[str]],
) -> None:
    """Assert interpretation returns non-empty feature ranking."""
    models, feature_names = fitted_models_and_features
    ranking = interpret_results(models, feature_names)

    assert len(ranking) > 0


def test_interpret_results_top_factors_in_feature_names(
    fitted_models_and_features: Tuple[dict, list[str]],
) -> None:
    """Assert top factors are in feature_names."""
    models, feature_names = fitted_models_and_features
    ranking = interpret_results(models, feature_names)

    for feat, _ in ranking:
        assert feat in feature_names


def test_interpret_results_returns_tuples_of_name_and_importance(
    fitted_models_and_features: Tuple[dict, list[str]],
) -> None:
    """Assert each ranking item is (feature_name, importance) tuple."""
    models, feature_names = fitted_models_and_features
    ranking = interpret_results(models, feature_names)

    for item in ranking:
        assert isinstance(item, tuple)
        assert len(item) == 2
        assert isinstance(item[0], str)
        assert isinstance(item[1], (int, float))
