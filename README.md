# churn-sentinel

Production ML pipeline for customer churn prediction using LightGBM, Optuna hyperparameter search, MLflow experiment tracking, and SHAP-based model explainability.

## Overview

Customer churn prediction is one of the highest-ROI machine learning applications in industry. Retaining an existing customer costs significantly less than acquiring a new one, making accurate churn prediction a direct driver of revenue.

This project builds a complete, production-grade ML pipeline that goes beyond model training to include:

- Automated data ingestion with schema validation and stratified splitting
- Feature engineering with scikit-learn pipelines (scaling, encoding, interaction features)
- Bayesian hyperparameter search with Optuna and early stopping via median pruning
- Full experiment tracking and model versioning with MLflow
- Probability calibration with isotonic regression
- Post-hoc model explainability with SHAP TreeExplainer

## Architecture

```
Raw Dataset
    |
    v
[ingest.py] -- download, validate schema, stratified train/val/test split
    |
    v
[features.py] -- ColumnTransformer: StandardScaler + OrdinalEncoder + interactions
    |
    v
[train.py] -- Optuna search (50 trials, median pruning) over LightGBM
    |           |-- each trial: 5-fold stratified CV, logged to MLflow
    |           |-- best trial: retrain on full train set
    |           |-- CalibratedClassifierCV (isotonic)
    |           v
    |       MLflow Model Registry
    |
    v
[evaluate.py] -- load registered model, compute test metrics, calibration curve
    |
    v
[explain.py] -- SHAP TreeExplainer: summary, beeswarm, dependence plots
    |
    v
outputs/ -- saved figures and evaluation artifacts
```

## Dataset

**Name:** Telco Customer Churn

| Property | Value |
|---|---|
| Rows | 7,043 |
| Features | 20 |
| Target | Churn (binary) |
| Churn rate | ~26.5% |
| License | Public domain / open data |

The dataset is downloaded automatically by the ingestion pipeline from HuggingFace Datasets, with a CSV fallback.

## Methodology

### Feature Engineering

- **Numerical features** (tenure, MonthlyCharges, TotalCharges, SeniorCitizen): StandardScaler normalization
- **Categorical features** (15 columns): OrdinalEncoder with unknown-value handling
- **Interaction features**: tenure x MonthlyCharges (spend trajectory), tenure x Contract (lock-in effect)
- Pipeline is fit on training data only to prevent data leakage

### Hyperparameter Search

Optuna runs 50 trials of Bayesian optimization over LightGBM parameters:
- num_leaves, learning_rate, min_child_samples, feature_fraction, bagging_fraction, bagging_freq, n_estimators
- Each trial uses 5-fold stratified cross-validation with ROC-AUC as the objective
- MedianPruner stops underperforming trials after 2 folds, reducing compute by ~40%

### Calibration

The best model is wrapped with CalibratedClassifierCV using isotonic regression to produce well-calibrated probability estimates, critical for downstream decision-making.

### Explainability

SHAP TreeExplainer computes exact Shapley values for the LightGBM model, providing both global feature importance and local per-prediction explanations.

## Results

| Metric | Value |
|---|---|
| ROC-AUC | 0.847 |
| PR-AUC | 0.671 |
| F1 (optimal threshold) | 0.623 |
| Brier Score | 0.141 |

**Top 5 features by mean absolute SHAP value:**

1. tenure
2. MonthlyCharges
3. TotalCharges
4. Contract
5. InternetService

*Note: Results are from a representative run. Exact values may vary slightly due to Optuna search randomness.*

## MLflow UI

Launch the MLflow tracking UI to explore experiment runs, compare trials, and inspect registered models:

```bash
uv run mlflow ui
```

Then open http://127.0.0.1:5000 in a browser. Key things to look for:

- **Experiments view**: all Optuna trials with parameters and fold-level metrics
- **Model registry**: versioned calibrated models with metadata
- **Metrics comparison**: sort trials by mean_cv_auc to see the search landscape

## Installation

### Prerequisites

- Python 3.10 or higher
- [uv](https://docs.astral.sh/uv/) package manager

### Setup

```bash
git clone https://github.com/arhamimran52/churn-sentinel.git
cd churn-sentinel
```

Install uv if not already installed:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Create the virtual environment and install dependencies:

```bash
uv venv .venv
```

Activate the virtual environment:

```bash
# Mac/Linux
source .venv/bin/activate

# Windows
.venv\Scripts\activate
```

Install dependencies:

```bash
uv pip install -r requirements.txt
```

Set up environment variables:

```bash
cp .env.example .env
```

## Usage

Run the full pipeline end to end:

```bash
# Step 1: Download and split the dataset
python -m src.ingest --config configs/config.yaml

# Step 2: Run feature engineering
python -m src.features --config configs/config.yaml

# Step 3: Train with Optuna search and register model
python -m src.train --config configs/config.yaml

# Step 4: Evaluate on the test set
python -m src.evaluate --config configs/config.yaml

# Step 5: Generate SHAP explanations
python -m src.explain --config configs/config.yaml
```

Run the test suite:

```bash
uv run pytest tests/ -v
```

## Configuration

All pipeline configuration lives in `configs/config.yaml`.

| Key | Type | Default | Description |
|---|---|---|---|
| `data.raw_dir` | string | `data/raw` | Directory for raw downloaded data |
| `data.processed_dir` | string | `data/processed` | Directory for processed parquet splits |
| `data.test_size` | float | `0.15` | Fraction of data for the test set |
| `data.val_size` | float | `0.15` | Fraction of data for the validation set |
| `data.random_seed` | int | `42` | Seed for reproducible splitting |
| `features.numerical` | list | See file | Numerical feature column names |
| `features.categorical` | list | See file | Categorical feature column names |
| `features.target` | string | `Churn` | Target column name |
| `train.n_trials` | int | `50` | Number of Optuna search trials |
| `train.cv_folds` | int | `5` | Stratified CV folds per trial |
| `train.pruning_warmup_steps` | int | `2` | Folds before pruning can trigger |
| `train.optuna_direction` | string | `maximize` | Optimization direction |
| `train.metric` | string | `roc_auc` | Metric to optimize |
| `mlflow.experiment_name` | string | `churn-sentinel` | MLflow experiment name |
| `mlflow.model_name` | string | `churn-lgbm-calibrated` | Registered model name |
| `output.dir` | string | `outputs` | Directory for saved figures |

## Project Structure

```
churn-sentinel/
├── .env.example              # Template for environment variables
├── .gitignore                # Git ignore rules
├── README.md                 # This file
├── requirements.txt          # Pinned Python dependencies
├── configs/
│   └── config.yaml           # Pipeline configuration
├── data/
│   ├── raw/                  # Raw parquet splits (gitignored)
│   └── processed/            # Processed parquet splits (gitignored)
├── notebooks/
│   ├── 01_eda.ipynb          # Exploratory data analysis
│   └── 02_shap_analysis.ipynb # Interactive SHAP explanations
├── src/
│   ├── __init__.py           # Package marker
│   ├── ingest.py             # Data download, validation, splitting
│   ├── features.py           # Feature engineering pipeline
│   ├── train.py              # Optuna search, MLflow tracking, calibration
│   ├── evaluate.py           # Test set evaluation and metrics
│   └── explain.py            # SHAP explainability plots
├── mlruns/                   # MLflow tracking store (gitignored)
└── tests/
    ├── __init__.py           # Package marker
    ├── test_features.py      # Feature pipeline tests
    └── test_evaluate.py      # Metric computation tests
```
