"""SHAP-based model explainability for the churn prediction model."""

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
import shap
import yaml
from dotenv import load_dotenv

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


def extract_base_estimator(model: Any) -> Any:
    """Extract the base LightGBM estimator from a CalibratedClassifierCV.

    Navigates through the calibration wrapper to find the underlying
    tree-based model that SHAP TreeExplainer can work with.

    Args:
        model: Calibrated model (CalibratedClassifierCV) or raw estimator.

    Returns:
        The base LightGBM estimator.
    """
    if hasattr(model, "calibrated_classifiers_"):
        # CalibratedClassifierCV stores fitted calibrators
        base = model.calibrated_classifiers_[0].estimator
        logger.info("Extracted base estimator from CalibratedClassifierCV")
        return base
    return model


def compute_shap_values(
    model: Any,
    x_test: np.ndarray,
    feature_names: list[str],
) -> shap.Explanation:
    """Compute SHAP values using TreeExplainer.

    Args:
        model: The base tree model (LightGBM).
        x_test: Test feature matrix.
        feature_names: List of feature names.

    Returns:
        SHAP Explanation object containing values and metadata.
    """
    base_model = extract_base_estimator(model)
    explainer = shap.TreeExplainer(base_model)
    shap_values = explainer(pd.DataFrame(x_test, columns=feature_names))
    logger.info("SHAP values computed for %d samples", len(x_test))
    return shap_values


def plot_summary(shap_values: shap.Explanation, output_dir: Path) -> None:
    """Generate and save a SHAP summary bar plot.

    Shows the mean absolute SHAP value for each feature, indicating
    global feature importance.

    Args:
        shap_values: SHAP Explanation object.
        output_dir: Directory to save the plot.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 8))
    shap.plots.bar(shap_values, show=False, ax=ax)
    fig.tight_layout()
    fig.savefig(output_dir / "shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Summary plot saved to %s", output_dir / "shap_summary.png")


def plot_beeswarm(shap_values: shap.Explanation, output_dir: Path) -> None:
    """Generate and save a SHAP beeswarm plot.

    Shows the distribution of SHAP values per feature across all samples,
    colored by feature value.

    Args:
        shap_values: SHAP Explanation object.
        output_dir: Directory to save the plot.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 8))
    shap.plots.beeswarm(shap_values, show=False)
    fig = plt.gcf()
    fig.tight_layout()
    fig.savefig(output_dir / "shap_beeswarm.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Beeswarm plot saved to %s", output_dir / "shap_beeswarm.png")


def plot_dependence(
    shap_values: shap.Explanation,
    feature_name: str,
    output_dir: Path,
) -> None:
    """Generate and save a SHAP dependence plot for a specific feature.

    Shows how the SHAP value for a single feature varies with the feature's
    value, colored by the strongest interacting feature.

    Args:
        shap_values: SHAP Explanation object.
        feature_name: Name of the feature to plot.
        output_dir: Directory to save the plot.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 6))
    shap.plots.scatter(shap_values[:, feature_name], show=False, ax=ax)
    ax.set_title(f"SHAP Dependence: {feature_name}")
    fig.tight_layout()
    fig.savefig(
        output_dir / f"shap_dependence_{feature_name}.png",
        dpi=150,
        bbox_inches="tight",
    )
    plt.close(fig)
    logger.info(
        "Dependence plot for '%s' saved to %s",
        feature_name,
        output_dir / f"shap_dependence_{feature_name}.png",
    )


def get_top_feature(shap_values: shap.Explanation) -> str:
    """Identify the feature with the highest mean absolute SHAP value.

    Args:
        shap_values: SHAP Explanation object.

    Returns:
        Name of the most important feature.
    """
    mean_abs = np.abs(shap_values.values).mean(axis=0)
    top_idx = int(np.argmax(mean_abs))
    return str(shap_values.feature_names[top_idx])


def main(config_path: str) -> None:
    """Run the full SHAP explainability pipeline.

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

    logger.info("Test data: %d samples, %d features", *x_test.shape)

    # Load model
    model = load_registered_model(config)

    # Compute SHAP values
    shap_values = compute_shap_values(model, x_test, feature_cols)

    # Generate plots
    plot_summary(shap_values, output_dir)
    plot_beeswarm(shap_values, output_dir)

    top_feature = get_top_feature(shap_values)
    logger.info("Top feature by mean |SHAP|: %s", top_feature)
    plot_dependence(shap_values, top_feature, output_dir)

    logger.info("Explainability pipeline complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate SHAP explanations")
    parser.add_argument(
        "--config", type=str, required=True, help="Path to the YAML config file"
    )
    args = parser.parse_args()
    main(args.config)
