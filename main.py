"""Orchestration entry point for heart disease prediction pipeline."""

import json

from src.build_models import build_models
from src.explore_data import explore_health_data
from src.interpret_results import interpret_results

SAMPLE_RECORDS_COUNT = 5


def main() -> None:
    """Run the full heart disease prediction pipeline."""
    X, y, feature_names, records = explore_health_data()

    sample = records[:SAMPLE_RECORDS_COUNT]
    print("\nSample data used for prediction (array of objects):")
    print(json.dumps(sample, indent=2, default=str))

    models, metrics = build_models(X, y, feature_names)
    interpret_results(models, feature_names)


if __name__ == "__main__":
    main()
