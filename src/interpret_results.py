"""Result interpretation and feature importance for heart disease prediction."""

from typing import Any

import numpy as np


def interpret_results(
    models: dict[str, Any],
    feature_names: list[str],
) -> list[tuple[str, float]]:
    """
    Interpret model results by ranking feature importance.

    Uses feature_importances_ from tree-based models (Random Forest,
    Gradient Boosting) to identify the most important predictors.

    Args:
        models: Dict mapping model names to fitted estimators.
        feature_names: List of feature names corresponding to model inputs.

    Returns:
        List of (feature_name, importance) tuples sorted by importance descending.
    """
    importance_by_feature: dict[str, list[float]] = {f: [] for f in feature_names}

    for name, model in models.items():
        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
            for i, feat in enumerate(feature_names):
                if i < len(importances):
                    importance_by_feature[feat].append(float(importances[i]))

    averaged: list[tuple[str, float]] = []
    for feat, values in importance_by_feature.items():
        if values:
            avg = float(np.mean(values))
            averaged.append((feat, avg))

    averaged.sort(key=lambda x: x[1], reverse=True)

    print("\nFeature Importance (top predictors of heart disease):")
    for i, (feat, imp) in enumerate(averaged, 1):
        print(f"  {i}. {feat}: {imp:.4f}")

    if not averaged:
        print("  (No tree-based models available for feature importance)")

    return averaged
