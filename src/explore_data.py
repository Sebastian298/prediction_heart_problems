"""Data exploration for heart disease prediction."""

from pathlib import Path
from typing import Any, List, Optional, Tuple

import numpy as np

from src.data_loader import load_heart_disease_data


def explore_health_data(
    force_download: bool = False,
    data_path: Optional[Path] = None,
) -> Tuple[np.ndarray, np.ndarray, list[str], List[dict[str, Any]]]:
    """
    Load and explore heart disease health data.

    Analyzes anonymized medical records to understand factors that best
    predict heart problems. Prints summary statistics and class distribution.

    Args:
        force_download: If True, re-download dataset from Kaggle.
        data_path: Optional path to CSV for testing; skips download if set.

    Returns:
        Tuple of (X, y, feature_names, records) for downstream use.
        records is a list of dicts for interpretable data inspection.
    """
    X, y, feature_names, records = load_heart_disease_data(
        force_download=force_download, data_path=data_path
    )

    n_samples, n_features = X.shape
    n_healthy = int(np.sum(y == 0))
    n_at_risk = int(np.sum(y == 1))

    print("Heart Health Data Analysis")
    print(f"Samples: {n_samples}, Features: {n_features}")
    print(f"Healthy patients: {n_healthy}, At-risk patients: {n_at_risk}")
    print(f"Feature names: {feature_names}")
    print(f"Data records (interpretable): {len(records)} objects loaded")

    return X, y, feature_names, records
