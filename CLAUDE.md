# CLAUDE.md — churn-sentinel

## 1. Project Overview

**Repo:** churn-sentinel

**Description:** Production ML pipeline for customer churn prediction using LightGBM, Optuna hyperparameter search, MLflow experiment tracking, and SHAP-based model explainability.

Customer churn prediction is one of the highest-ROI ML applications in industry. Retaining an existing customer costs significantly less than acquiring a new one. This project builds a full production ML pipeline on the Telco Customer Churn dataset, going beyond model training to include feature engineering, calibrated probabilities, hyperparameter search with pruning, full experiment tracking, and post-hoc explainability with SHAP.

**Domain:** ML Engineering / Customer Analytics. Intended for ML engineers, data scientists, and hiring managers evaluating production ML system design.

## 2. Architecture

### Folder Tree

```
churn-sentinel/
├── .env.example              # Template for required environment variables
├── .gitignore                # Git ignore rules
├── CLAUDE.md                 # This file — project rules and reference
├── README.md                 # Public-facing documentation
├── requirements.txt          # Pinned Python dependencies
├── configs/
│   └── config.yaml           # All pipeline configuration: paths, feature lists, search space, MLflow URI
├── data/
│   ├── raw/                  # Raw downloaded dataset (gitignored contents)
│   └── processed/            # Train/val/test parquet splits after feature engineering
├── notebooks/
│   ├── 01_eda.ipynb          # Exploratory data analysis: distributions, correlations, missing values
│   └── 02_shap_analysis.ipynb # Interactive SHAP force plots and waterfall charts
├── src/
│   ├── __init__.py           # Package marker
│   ├── ingest.py             # Download dataset, validate schema, stratified train/val/test split, save parquet
│   ├── features.py           # ColumnTransformer pipeline: scaling, encoding, interaction features
│   ├── train.py              # Optuna search over LightGBM, MLflow logging, CalibratedClassifierCV, model registry
│   ├── evaluate.py           # Load registered model, compute ROC-AUC, PR-AUC, F1, Brier score, calibration curve
│   └── explain.py            # SHAP TreeExplainer: summary plot, beeswarm plot, dependence plot, save figures
├── mlruns/                   # MLflow tracking store (gitignored)
└── tests/
    ├── __init__.py           # Package marker
    ├── test_features.py      # Feature pipeline shape validation and data leakage checks
    └── test_evaluate.py      # Metric computation tests against known inputs
```

### Data Flow

1. `src/ingest.py` downloads the Telco Customer Churn dataset from HuggingFace (or CSV fallback), validates the schema, performs stratified train/validation/test splitting, and writes raw splits as parquet files to `data/raw/`.
2. `src/features.py` reads raw parquet splits, fits a scikit-learn ColumnTransformer pipeline on the training split only, transforms all splits, and writes processed parquet files to `data/processed/`.
3. `src/train.py` reads processed training data, runs Optuna hyperparameter search over LightGBM with 5-fold stratified CV, logs every trial as a nested MLflow run, retrains the best model on the full training set, wraps it with CalibratedClassifierCV (isotonic regression), and registers the calibrated model in the MLflow model registry.
4. `src/evaluate.py` loads the registered model from MLflow, evaluates on the held-out test split, and outputs ROC-AUC, PR-AUC, F1 at optimal threshold, Brier score, and a calibration curve saved to `outputs/`.
5. `src/explain.py` computes SHAP TreeExplainer values on the test set, generates summary, beeswarm, and top-feature dependence plots, and saves all figures to `outputs/`.

## 3. Tech Stack

| Library | Version | Purpose |
|---|---|---|
| lightgbm | 4.3.0 | Gradient boosting model for churn classification |
| scikit-learn | 1.4.2 | Feature preprocessing pipelines, calibration, metrics |
| optuna | 3.6.1 | Bayesian hyperparameter search with median pruning |
| mlflow | 2.13.0 | Experiment tracking, model logging, model registry |
| shap | 0.45.1 | TreeExplainer for post-hoc model explainability |
| pandas | 2.2.2 | Data manipulation and parquet I/O |
| numpy | 1.26.4 | Numerical operations |
| pyarrow | 16.1.0 | Parquet read/write backend |
| pyyaml | 6.0.1 | YAML config file parsing |
| matplotlib | 3.9.0 | Plotting for calibration curves and SHAP figures |
| python-dotenv | 1.0.1 | Load environment variables from .env |
| pytest | 8.2.2 | Unit testing framework |
| datasets | latest | HuggingFace Datasets for data download |

**Python version:** 3.10 or higher required.

## 4. Development Commands

Install uv (if not already installed):
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Create the virtual environment inside the project folder:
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

Install all dependencies:
```bash
uv pip install -r requirements.txt
```

Run the full pipeline end to end:
```bash
python -m src.ingest --config configs/config.yaml
python -m src.features --config configs/config.yaml
python -m src.train --config configs/config.yaml
python -m src.evaluate --config configs/config.yaml
python -m src.explain --config configs/config.yaml
```

Run the full test suite:
```bash
uv run pytest tests/ -v
```

Launch the MLflow UI:
```bash
uv run mlflow ui
```

## 5. Coding Constraints

- No emojis anywhere in any file.
- No mention of AI tools, code generators, or automated authorship in any file.
- All functions must have type hints on all parameters and return values.
- All functions must have docstrings describing what they do, their parameters, and their return values.
- No hardcoded absolute paths. Use `pathlib.Path` for all file system operations and read paths from `configs/config.yaml`.
- No secrets in code. All credentials and sensitive values must be loaded from environment variables using `python-dotenv`.
- All imports must resolve. No unused imports.
- Every function must be fully implemented. No placeholder comments like `# TODO`, `pass`, or `raise NotImplementedError`.
- No `print()` for logging. Use Python's `logging` module.

## 6. Environment Variables

| Variable | Controls | Required |
|---|---|---|
| `MLFLOW_TRACKING_URI` | URI for the MLflow tracking server. Defaults to `./mlruns` (local file store) if not set. | Optional |

The `.env.example` file contains all variables with placeholder values. Copy it to `.env` and fill in actual values before running the pipeline.

## 7. Configuration

**Location:** `configs/config.yaml`

| Key | Type | Default | Controls |
|---|---|---|---|
| `data.raw_dir` | string | `data/raw` | Directory for raw downloaded data |
| `data.processed_dir` | string | `data/processed` | Directory for processed parquet splits |
| `data.test_size` | float | `0.15` | Fraction of data reserved for test split |
| `data.val_size` | float | `0.15` | Fraction of data reserved for validation split |
| `data.random_seed` | int | `42` | Seed for reproducible splitting |
| `features.numerical` | list[str] | See config file | Column names treated as numerical features |
| `features.categorical` | list[str] | See config file | Column names treated as categorical features |
| `features.target` | string | `Churn` | Name of the target column |
| `train.n_trials` | int | `50` | Number of Optuna search trials |
| `train.cv_folds` | int | `5` | Number of stratified CV folds per trial |
| `train.pruning_warmup_steps` | int | `2` | Folds completed before pruning can trigger |
| `train.optuna_direction` | string | `maximize` | Optimization direction for the objective |
| `train.metric` | string | `roc_auc` | Metric to optimize during search |
| `mlflow.experiment_name` | string | `churn-sentinel` | MLflow experiment name |
| `mlflow.model_name` | string | `churn-lgbm-calibrated` | Registered model name in MLflow registry |
| `output.dir` | string | `outputs` | Directory for saved figures and evaluation artifacts |

## 8. Testing

**Test file locations:**
- `tests/test_features.py`
- `tests/test_evaluate.py`

**What each test covers:**

- `test_features.py::test_pipeline_no_data_leakage` — Fits the feature pipeline on a small synthetic training set, transforms a separate synthetic validation set, and asserts that the validation set statistics (mean, variance of scaled numericals) differ from the training set statistics. This confirms the pipeline does not leak training fit information into validation data.
- `test_evaluate.py::test_roc_auc_known_input` — Passes a manually constructed array of predicted probabilities and binary labels where the known ROC-AUC is 1.0 (perfect separation) and a second array where it is 0.5 (random), then asserts the computed values match within a tolerance of 0.001.

Run the full test suite:
```bash
uv run pytest tests/ -v
```

## 9. Git Rules

- Commit messages: plain English, imperative mood, under 72 characters. Example: `Add stratified splitting to ingest pipeline`.
- All work happens on `main`. No branch naming convention required.
- Never commit any of the following:
  - Model artifacts (`.pkl`, `.joblib`, `.bin`, saved model directories)
  - API keys, secrets, or `.env` files
  - Dataset archives or raw data files (`data/raw/`, `data/processed/`)
  - MLflow tracking store (`mlruns/`)
  - Generated outputs (`outputs/`)
  - Virtual environment (`.venv/`)
  - `__pycache__/` directories or `.pyc` files

## 10. Definition of Done

Before any code is considered complete and committable, all of the following must be true:

- [ ] All pipeline stages (`ingest`, `features`, `train`, `evaluate`, `explain`) run end to end without errors
- [ ] `uv run pytest tests/ -v` passes with zero failures
- [ ] All functions have type hints on every parameter and return value
- [ ] All functions have docstrings
- [ ] No unused imports exist in any source file
- [ ] No hardcoded absolute paths exist in any source file
- [ ] No secrets or credentials appear in any committed file
- [ ] No emojis appear in any file
- [ ] No placeholder comments (`TODO`, `pass`, `NotImplementedError`) remain in source files
- [ ] `configs/config.yaml` contains all configuration values referenced by source code
- [ ] `.gitignore` excludes `mlruns/`, `data/`, `outputs/`, `__pycache__/`, `.env`, `.venv/`
- [ ] MLflow UI launches and displays logged experiments when running `uv run mlflow ui`
- [ ] SHAP plots are saved to the `outputs/` directory after running `src/explain.py`
