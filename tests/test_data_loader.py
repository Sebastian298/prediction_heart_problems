"""Tests for data_loader module."""

from pathlib import Path

import numpy as np
import pytest

from src.data_loader import load_heart_disease_data


@pytest.fixture
def fixture_csv_path() -> Path:
    """Return path to test fixture CSV."""
    return Path(__file__).resolve().parent / "fixtures" / "heart_sample.csv"


def test_load_heart_disease_data_returns_valid_shapes(
    fixture_csv_path: Path,
) -> None:
    """Assert load_heart_disease_data returns X, y, feature_names, records."""
    X, y, feature_names, records = load_heart_disease_data(data_path=fixture_csv_path)

    assert X.shape[0] == y.shape[0]
    assert X.shape[1] == len(feature_names)
    assert len(feature_names) > 0
    assert len(records) == X.shape[0]


def test_load_heart_disease_data_class_counts_sum_to_total(
    fixture_csv_path: Path,
) -> None:
    """Assert class counts sum to total samples."""
    X, y, _, _ = load_heart_disease_data(data_path=fixture_csv_path)

    n_total = X.shape[0]
    n_class_0 = int(np.sum(y == 0))
    n_class_1 = int(np.sum(y == 1))

    assert n_class_0 + n_class_1 == n_total


def test_load_heart_disease_data_handles_missing_values() -> None:
    """Assert loader handles missing values (?) in data."""
    import tempfile

    import pandas as pd

    df = pd.DataFrame(
        {
            "age": [50, 60, 70],
            "sex": [1, 0, 1],
            "cp": [1, 2, 3],
            "trestbps": [120, 140, 130],
            "chol": [200, "?", 250],
            "fbs": [0, 1, 0],
            "restecg": [0, 1, 0],
            "thalach": [150, 160, 140],
            "exang": [0, 0, 1],
            "oldpeak": [0.5, 1.0, 1.5],
            "slope": [1, 2, 1],
            "ca": [0, 1, 0],
            "thal": [1, 2, 1],
            "target": [0, 1, 1],
        }
    )

    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        df.to_csv(f.name, index=False)
        tmp_path = Path(f.name)

    try:
        X, y, _, _ = load_heart_disease_data(data_path=tmp_path)
        assert X.shape[0] == 3
        assert not np.any(np.isnan(X))
    finally:
        tmp_path.unlink(missing_ok=True)


def test_load_heart_disease_data_binarizes_target(
    fixture_csv_path: Path,
) -> None:
    """Assert target is binarized to 0 and 1 only."""
    _, y, _, _ = load_heart_disease_data(data_path=fixture_csv_path)

    assert set(np.unique(y)) <= {0, 1}


def test_load_heart_disease_data_invalid_path_raises() -> None:
    """Assert invalid path raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_heart_disease_data(data_path=Path("/nonexistent/path.csv"))


def test_load_heart_disease_data_returns_interpretable_records(
    fixture_csv_path: Path,
) -> None:
    """Assert records is a list of dicts with feature keys and target."""
    _, _, feature_names, records = load_heart_disease_data(data_path=fixture_csv_path)

    assert isinstance(records, list)
    assert len(records) > 0
    for record in records:
        assert isinstance(record, dict)
        assert "target" in record
        for feat in feature_names:
            assert feat in record
