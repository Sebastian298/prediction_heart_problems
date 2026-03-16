"""Data loading and preprocessing for heart disease prediction."""

from pathlib import Path
from typing import Any, List, Optional, Tuple

import numpy as np
import pandas as pd
from dotenv import load_dotenv

load_dotenv()


DATASET_ID = "sid321axn/heart-statlog-cleveland-hungary-final"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
FEATURE_COLUMNS = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]
TARGET_COLUMN = "target"


def _ensure_data_dir() -> Path:
    """Create data directory if it does not exist."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return DATA_DIR


def _download_dataset() -> None:
    """Download dataset from Kaggle if not already present."""
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi

        api = KaggleApi()
        api.authenticate()
        _ensure_data_dir()
        api.dataset_download_files(
            DATASET_ID,
            path=str(DATA_DIR),
            unzip=True,
        )
    except Exception as e:
        raise RuntimeError(
            f"Failed to download dataset. Set KAGGLE_USERNAME and KAGGLE_KEY in "
            f".env, or place kaggle.json in ~/.kaggle/ (or %USERPROFILE%\\.kaggle\\ "
            f"on Windows). Error: {e}"
        ) from e


def _find_csv_path() -> Path:
    """Locate the heart disease CSV file in the data directory."""
    data_dir = _ensure_data_dir()
    csv_files = list(data_dir.rglob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"No CSV file found in {data_dir}. Run with dataset download first."
        )
    for path in csv_files:
        df_sample = pd.read_csv(path, nrows=5)
        df_sample = _normalize_columns(df_sample)
        if "age" in df_sample.columns:
            return path
        target_cols = ["target", "num", "goal", "disease"]
        if any(c in df_sample.columns for c in target_cols):
            return path
    return csv_files[0]


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names to lowercase for matching."""
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    return df


def _load_and_preprocess(
    csv_path: Path,
) -> Tuple[pd.DataFrame, pd.Series, list[str], List[dict[str, Any]]]:
    """Load CSV and preprocess: handle missing values, binarize target."""
    df = pd.read_csv(csv_path)
    df = _normalize_columns(df)

    target_col = None
    for col in ["target", "num", "goal"]:
        if col in df.columns:
            target_col = col
            break
    if target_col is None:
        raise ValueError(
            f"Dataset must have 'target', 'num', or 'goal' column. Found: {list(df.columns)}"
        )

    feature_cols = [c for c in FEATURE_COLUMNS if c in df.columns]
    if not feature_cols:
        feature_cols = [c for c in df.columns if c != target_col and df[c].dtype in ["int64", "float64"]]

    df = df[feature_cols + [target_col]].copy()

    for col in df.columns:
        if df[col].dtype == object or df[col].astype(str).str.contains(r"\?", regex=True).any():
            df[col] = pd.to_numeric(df[col].replace("?", np.nan), errors="coerce")

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for col in numeric_cols:
        if col != target_col and df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    df = df.dropna(subset=[target_col])
    y = (df[target_col] > 0).astype(int)
    X = df[feature_cols]

    df_records = df[feature_cols].copy()
    df_records["target"] = y.values
    records = df_records.to_dict(orient="records")

    return X, y, feature_cols, records


def load_heart_disease_data(
    force_download: bool = False,
    data_path: Optional[Path] = None,
) -> Tuple[np.ndarray, np.ndarray, list[str], List[dict[str, Any]]]:
    """
    Load heart disease dataset from Kaggle or local data directory.

    Downloads the dataset via Kaggle API if not present. Preprocesses:
    - Handles missing values (?)
    - Binarizes target: 0 = no disease, 1 = disease

    Args:
        force_download: If True, re-download dataset even if local copy exists.
        data_path: Optional path to CSV file for testing; skips download if set.

    Returns:
        Tuple of (X, y, feature_names, records) where X is feature matrix,
        y is target, and records is a list of dicts for interpretable data.
    """
    if data_path is not None:
        csv_path = Path(data_path)
        if not csv_path.exists():
            raise FileNotFoundError(f"Data path not found: {data_path}")
    else:
        data_dir = _ensure_data_dir()
        csv_files = list(data_dir.rglob("*.csv"))

        if force_download or not csv_files:
            _download_dataset()

        csv_path = _find_csv_path()
    X, y, feature_names, records = _load_and_preprocess(csv_path)

    return X.values, y.values, feature_names, records
