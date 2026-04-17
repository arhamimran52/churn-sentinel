"""Optuna hyperparameter search with MLflow tracking and model calibration."""

import argparse
import logging
import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import mlflow
import numpy as np
import optuna
import pandas as pd
import yaml
from dotenv import load_dotenv
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# Suppress Optuna's verbose trial logging
optuna.logging.set_verbosity(optuna.logging.WARNING)


def load_config(config_path: str) -> dict[str, Any]:
    """Load the YAML configuration file.

    Args:
        config_path: Path to the YAML config file.

    Returns:
        Dictionary containing configuration values.
    """
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def create_objective(
    x_train: np.ndarray,
    y_train: np.ndarray,
    cv_folds: int,
    random_seed: int,
    pruning_warmup_steps: int,
    parent_run_id: str,
    experiment_id: str,
) -> Any:
    """Create an Optuna objective function for LightGBM hyperparameter search.

    The returned callable samples hyperparameters, runs stratified k-fold
    cross-validation, logs each trial to MLflow as a nested run, and reports
    fold-level metrics for Optuna pruning.

    Args:
        x_train: Training feature matrix.
        y_train: Training target vector.
        cv_folds: Number of stratified cross-validation folds.
        random_seed: Random seed for reproducibility.
        pruning_warmup_steps: Minimum folds before pruning can trigger.
        parent_run_id: MLflow parent run ID for nesting.
        experiment_id: MLflow experiment ID.

    Returns:
        Callable objective function for Optuna.
    """

    def objective(trial: optuna.Trial) -> float:
        """Evaluate a single Optuna trial with cross-validation.

        Args:
            trial: Optuna trial object for parameter sampling.

        Returns:
            Mean ROC-AUC across all folds.
        """
        params = {
            "objective": "binary",
            "metric": "auc",
            "verbosity": -1,
            "n_jobs": -1,
            "random_state": random_seed,
            "num_leaves": trial.suggest_int("num_leaves", 20, 150),
            "learning_rate": trial.suggest_float(
                "learning_rate", 0.01, 0.3, log=True
            ),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.4, 1.0),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.4, 1.0),
            "bagging_freq": trial.suggest_int("bagging_freq", 1, 7),
            "n_estimators": trial.suggest_int("n_estimators", 100, 1000),
        }

        skf = StratifiedKFold(
            n_splits=cv_folds, shuffle=True, random_state=random_seed
        )
        fold_scores: list[float] = []

        with mlflow.start_run(
            run_name=f"trial_{trial.number}",
            nested=True,
            experiment_id=experiment_id,
        ):
            mlflow.log_params(params)

            for fold_idx, (train_idx, val_idx) in enumerate(
                skf.split(x_train, y_train)
            ):
                x_fold_train = x_train[train_idx]
                y_fold_train = y_train[train_idx]
                x_fold_val = x_train[val_idx]
                y_fold_val = y_train[val_idx]

                model = lgb.LGBMClassifier(**params)
                model.fit(
                    x_fold_train,
                    y_fold_train,
                    eval_set=[(x_fold_val, y_fold_val)],
                    callbacks=[lgb.log_evaluation(period=0)],
                )

                from sklearn.metrics import roc_auc_score

                y_pred_proba = model.predict_proba(x_fold_val)[:, 1]
                fold_auc = roc_auc_score(y_fold_val, y_pred_proba)
                fold_scores.append(fold_auc)

                mlflow.log_metric(f"fold_{fold_idx}_auc", fold_auc)

                # Report intermediate value for pruning
                trial.report(fold_auc, fold_idx)
                if trial.should_prune():
                    mlflow.log_metric("pruned", 1)
                    raise optuna.TrialPruned()

            mean_auc = float(np.mean(fold_scores))
            mlflow.log_metric("mean_cv_auc", mean_auc)

        return mean_auc

    return objective


def train_final_model(
    x_train: np.ndarray,
    y_train: np.ndarray,
    best_params: dict[str, Any],
    random_seed: int,
) -> CalibratedClassifierCV:
    """Train the final model with best parameters and probability calibration.

    Retrains on the full training set with the best hyperparameters found
    by Optuna, then wraps the model with CalibratedClassifierCV using
    isotonic regression for well-calibrated probability estimates.

    Args:
        x_train: Full training feature matrix.
        y_train: Full training target vector.
        best_params: Best hyperparameters from Optuna search.
        random_seed: Random seed for reproducibility.

    Returns:
        Calibrated LightGBM classifier.
    """
    final_params = {
        "objective": "binary",
        "metric": "auc",
        "verbosity": -1,
        "n_jobs": -1,
        "random_state": random_seed,
        **best_params,
    }

    base_model = lgb.LGBMClassifier(**final_params)

    calibrated_model = CalibratedClassifierCV(
        estimator=base_model,
        method="isotonic",
        cv=5,
    )
    calibrated_model.fit(x_train, y_train)

    return calibrated_model


def main(config_path: str) -> None:
    """Run the full training pipeline with Optuna search and MLflow tracking.

    Args:
        config_path: Path to the YAML config file.
    """
    config = load_config(config_path)

    processed_dir = Path(config["data"]["processed_dir"])
    target_col = config["features"]["target"]

    # Load processed training data
    train_df = pd.read_parquet(processed_dir / "train.parquet")
    feature_cols = [c for c in train_df.columns if c != target_col]
    x_train = train_df[feature_cols].values
    y_train = train_df[target_col].values

    logger.info("Training data: %d samples, %d features", *x_train.shape)

    # Configure MLflow
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "./mlruns")
    mlflow.set_tracking_uri(tracking_uri)

    experiment_name = config["mlflow"]["experiment_name"]
    mlflow.set_experiment(experiment_name)
    experiment = mlflow.get_experiment_by_name(experiment_name)
    experiment_id = experiment.experiment_id

    n_trials = config["train"]["n_trials"]
    cv_folds = config["train"]["cv_folds"]
    random_seed = config["data"]["random_seed"]
    pruning_warmup_steps = config["train"]["pruning_warmup_steps"]

    with mlflow.start_run(run_name="optuna_search") as parent_run:
        parent_run_id = parent_run.info.run_id

        # Create Optuna study with median pruner
        pruner = optuna.pruners.MedianPruner(
            n_startup_trials=5,
            n_warmup_steps=pruning_warmup_steps,
        )
        study = optuna.create_study(
            direction=config["train"]["optuna_direction"],
            pruner=pruner,
            study_name="lgbm_churn",
        )

        objective = create_objective(
            x_train=x_train,
            y_train=y_train,
            cv_folds=cv_folds,
            random_seed=random_seed,
            pruning_warmup_steps=pruning_warmup_steps,
            parent_run_id=parent_run_id,
            experiment_id=experiment_id,
        )

        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

        logger.info(
            "Optuna search complete. Best trial: %d, Best AUC: %.4f",
            study.best_trial.number,
            study.best_value,
        )

        # Log best parameters to parent run
        mlflow.log_params(
            {f"best_{k}": v for k, v in study.best_params.items()}
        )
        mlflow.log_metric("best_cv_auc", study.best_value)

        # Train final calibrated model
        calibrated_model = train_final_model(
            x_train, y_train, study.best_params, random_seed
        )

        # Log and register the model
        model_name = config["mlflow"]["model_name"]
        mlflow.sklearn.log_model(
            calibrated_model,
            artifact_path="model",
            registered_model_name=model_name,
        )

        logger.info("Calibrated model registered as '%s'", model_name)

    logger.info("Training pipeline complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train LightGBM with Optuna search")
    parser.add_argument(
        "--config", type=str, required=True, help="Path to the YAML config file"
    )
    args = parser.parse_args()
    main(args.config)
