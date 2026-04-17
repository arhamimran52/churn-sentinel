"""Evaluate the registered model on the held-out test set."""

import argparse
import logging
import os
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import yaml
from dotenv import load_dotenv
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)

matplotlib.use("Agg")

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict[str, Any]:
    """Load the YAML configuration file.

    Args:
        config_path: Path to the YAML config file.

    Returns:
        Dictionary containing configuration values.
    """
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def compute_roc_auc(y_true: np.ndarray, y_pred_proba: np.ndarray) -> float:
    """Compute the ROC-AUC score.

    Args:
        y_true: Binary ground truth labels.
        y_pred_proba: Predicted probabilities for the positive class.

    Returns:
        ROC-AUC score as a float.
    """
    return float(roc_auc_score(y_true, y_pred_proba))


def compute_pr_auc(y_true: np.ndarray, y_pred_proba: np.ndarray) -> float:
    """Compute the Precision-Recall AUC (average precision) score.

    Args:
        y_true: Binary ground truth labels.
        y_pred_proba: Predicted probabilities for the positive class.

    Returns:
        PR-AUC score as a float.
    """
    return float(average_precision_score(y_true, y_pred_proba))


def compute_optimal_f1(y_true: np.ndarray, y_pred_proba: np.ndarray) -> tuple[float, float]:
    """Compute the F1 score at the optimal probability threshold.

    Searches across all thresholds from the precision-recall curve to find
    the one that maximizes the F1 score.

    Args:
        y_true: Binary ground truth labels.
        y_pred_proba: Predicted probabilities for the positive class.

    Returns:
        Tuple of (best F1 score, optimal threshold).
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_pred_proba)

    # Avoid division by zero
    f1_scores = np.where(
        (precision + recall) > 0,
        2 * (precision * recall) / (precision + recall),
        0.0,
    )

    # precision_recall_curve returns n+1 values; thresholds has n values
    best_idx = int(np.argmax(f1_scores[:-1]))
    return float(f1_scores[best_idx]), float(thresholds[best_idx])


def compute_brier_score(y_true: np.ndarray, y_pred_proba: np.ndarray) -> float:
    """Compute the Brier score for calibration quality.

    Args:
        y_true: Binary ground truth labels.
        y_pred_proba: Predicted probabilities for the positive class.

    Returns:
        Brier score as a float (lower is better).
    """
    return float(brier_score_loss(y_true, y_pred_proba))


def plot_calibration_curve(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    output_dir: Path,
) -> None:
    """Generate and save a calibration curve plot.

    Args:
        y_true: Binary ground truth labels.
        y_pred_proba: Predicted probabilities for the positive class.
        output_dir: Directory to save the plot.
    """
    prob_true, prob_pred = calibration_curve(y_true, y_pred_proba, n_bins=10)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(prob_pred, prob_true, marker="o", label="Calibrated model")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfectly calibrated")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives")
    ax.set_title("Calibration Curve")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)

    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "calibration_curve.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Calibration curve saved to %s", output_dir / "calibration_curve.png")


def load_registered_model(config: dict[str, Any]) -> Any:
    """Load the latest version of the registered model from MLflow.

    Args:
        config: Configuration dictionary with MLflow settings.

    Returns:
        The loaded model object.
    """
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "./mlruns")
    mlflow.set_tracking_uri(tracking_uri)

    model_name = config["mlflow"]["model_name"]

    client = mlflow.tracking.MlflowClient()
    versions = client.search_model_versions(f"name='{model_name}'")

    if not versions:
        raise RuntimeError(
            f"No registered model versions found for '{model_name}'"
        )

    latest_version = max(versions, key=lambda v: int(v.version))
    model_uri = f"models:/{model_name}/{latest_version.version}"

    logger.info("Loading model: %s (version %s)", model_name, latest_version.version)
    return mlflow.sklearn.load_model(model_uri)


def main(config_path: str) -> None:
    """Run the full evaluation pipeline on the test set.

    Args:
        config_path: Path to the YAML config file.
    """
    config = load_config(config_path)

    processed_dir = Path(config["data"]["processed_dir"])
    target_col = config["features"]["target"]
    output_dir = Path(config["output"]["dir"])

    # Load test data
    test_df = pd.read_parquet(processed_dir / "test.parquet")
    feature_cols = [c for c in test_df.columns if c != target_col]
    x_test = test_df[feature_cols].values
    y_test = test_df[target_col].values

    logger.info("Test data: %d samples", len(y_test))

    # Load registered model
    model = load_registered_model(config)

    # Generate predictions
    y_pred_proba = model.predict_proba(x_test)[:, 1]

    # Compute metrics
    roc_auc = compute_roc_auc(y_test, y_pred_proba)
    pr_auc = compute_pr_auc(y_test, y_pred_proba)
    f1, threshold = compute_optimal_f1(y_test, y_pred_proba)
    brier = compute_brier_score(y_test, y_pred_proba)

    logger.info("ROC-AUC:    %.4f", roc_auc)
    logger.info("PR-AUC:     %.4f", pr_auc)
    logger.info("F1 (opt):   %.4f (threshold=%.3f)", f1, threshold)
    logger.info("Brier:      %.4f", brier)

    # Log metrics to MLflow
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "./mlruns")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(config["mlflow"]["experiment_name"])

    with mlflow.start_run(run_name="evaluation"):
        mlflow.log_metric("test_roc_auc", roc_auc)
        mlflow.log_metric("test_pr_auc", pr_auc)
        mlflow.log_metric("test_f1_optimal", f1)
        mlflow.log_metric("test_f1_threshold", threshold)
        mlflow.log_metric("test_brier_score", brier)

    # Generate calibration curve
    plot_calibration_curve(y_test, y_pred_proba, output_dir)

    logger.info("Evaluation pipeline complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate the trained model")
    parser.add_argument(
        "--config", type=str, required=True, help="Path to the YAML config file"
    )
    args = parser.parse_args()
    main(args.config)
