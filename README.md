# Heart Disease Prediction

A Python project that predicts heart disease from routine medical data using multiple classification algorithms. The system loads anonymized medical records from the Heart Statlog (Cleveland-Hungary) dataset, trains several classifiers, and identifies the most important predictive factors.

## Summary

- **Data source:** Kaggle Heart Disease Dataset (UCI)
- **Task:** Binary classification (healthy vs at-risk)
- **Models:** Logistic Regression, Random Forest, Gradient Boosting, SVM
- **Output:** Model metrics, feature importance ranking, sample data in object format

## Setup

### Prerequisites

- Python 3.10+
- Kaggle API token

### Installation

1. Clone the repository and create a virtual environment:

   ```bash
   python -m venv .venv
   .venv\Scripts\activate   # Windows
   # source .venv/bin/activate   # Linux/macOS
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Configure Kaggle authentication. Create a `.env` file in the project root:

   ```
   KAGGLE_USERNAME=your_username
   KAGGLE_KEY=your_api_key
   ```

   Alternatively, place `kaggle.json` in `~/.kaggle/` (or `%USERPROFILE%\.kaggle\` on Windows).

4. Run the pipeline:

   ```bash
   python main.py
   ```

   On first run, the dataset is downloaded to the `data/` folder. Subsequent runs use the local copy.

### Running Tests

```bash
python -m pytest tests/ -v
```

Tests use fixtures and do not require the Kaggle dataset to be downloaded.

## Project Structure

```
prediction_heart_problems/
├── main.py              # Pipeline entry point
├── requirements.txt
├── src/
│   ├── data_loader.py   # Dataset load and preprocessing
│   ├── explore_data.py  # Data exploration
│   ├── build_models.py  # Model training and evaluation
│   └── interpret_results.py  # Feature importance
├── data/                # Downloaded dataset (gitignored)
└── tests/
```
