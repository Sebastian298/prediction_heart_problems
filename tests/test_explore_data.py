"""Tests for explore_data module."""

from pathlib import Path

import numpy as np
import pytest

from src.explore_data import explore_health_data


@pytest.fixture
def fixture_csv_path() -> Path:
    """Return path to test fixture CSV."""
    return Path(__file__).resolve().parent / "fixtures" / "heart_sample.csv"


def test_explore_health_data_returns_correct_types(
    fixture_csv_path: Path,
) -> None:
    """Assert explore_health_data returns X, y, feature_names, records."""
    X, y, feature_names, records = explore_health_data(data_path=fixture_csv_path)

    assert isinstance(X, np.ndarray)
    assert isinstance(y, np.ndarray)
    assert isinstance(feature_names, list)
    assert all(isinstance(f, str) for f in feature_names)
    assert isinstance(records, list)
    assert all(isinstance(r, dict) for r in records)


def test_explore_health_data_returns_valid_shapes(
    fixture_csv_path: Path,
) -> None:
    """Assert X, y, and records have matching dimensions."""
    X, y, feature_names, records = explore_health_data(data_path=fixture_csv_path)

    assert X.shape[0] == y.shape[0]
    assert X.shape[1] == len(feature_names)
    assert len(records) == X.shape[0]


def test_explore_health_data_class_counts_sum_to_total(
    fixture_csv_path: Path,
) -> None:
    """Assert class counts sum to total samples."""
    X, y, _, _ = explore_health_data(data_path=fixture_csv_path)

    n_total = X.shape[0]
    n_healthy = int(np.sum(y == 0))
    n_at_risk = int(np.sum(y == 1))

    assert n_healthy + n_at_risk == n_total
