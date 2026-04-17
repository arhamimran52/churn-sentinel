"""Build and apply the feature engineering pipeline."""

import argparse
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import yaml
from dotenv import load_dotenv
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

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


def build_feature_pipeline(
    numerical_cols: list[str],
    categorical_cols: list[str],
) -> Pipeline:
    """Build a scikit-learn preprocessing pipeline with ColumnTransformer.

    Applies StandardScaler to numerical features and OrdinalEncoder to
    categorical features.

    Args:
        numerical_cols: List of numerical column names.
        categorical_cols: List of categorical column names.

    Returns:
        A scikit-learn Pipeline wrapping the ColumnTransformer.
    """
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_cols),
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                categorical_cols,
            ),
        ],
        remainder="drop",
    )

    pipeline = Pipeline(steps=[("preprocessor", preprocessor)])
    return pipeline


def add_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """Generate interaction features from the transformed data.

    Creates interaction terms between key numerical features that have
    business relevance for churn prediction.

    Args:
        df: DataFrame with preprocessed features.

    Returns:
        DataFrame with additional interaction columns appended.
    """
    df = df.copy()

    # Interaction: tenure * MonthlyCharges (captures spend trajectory)
    if "tenure" in df.columns and "MonthlyCharges" in df.columns:
        df["tenure_x_monthly"] = df["tenure"] * df["MonthlyCharges"]

    # Interaction: tenure * Contract (captures lock-in effect)
    if "tenure" in df.columns and "Contract" in df.columns:
        df["tenure_x_contract"] = df["tenure"] * df["Contract"]

    return df


def get_feature_names(
    pipeline: Pipeline,
    numerical_cols: list[str],
    categorical_cols: list[str],
) -> list[str]:
    """Extract feature names from the fitted pipeline.

    Args:
        pipeline: Fitted scikit-learn pipeline.
        numerical_cols: List of numerical column names.
        categorical_cols: List of categorical column names.

    Returns:
        List of feature names in the order they appear in the output.
    """
    return numerical_cols + categorical_cols


def transform_split(
    pipeline: Pipeline,
    df: pd.DataFrame,
    feature_names: list[str],
    target_col: str,
) -> pd.DataFrame:
    """Transform a single data split using the fitted pipeline.

    Args:
        pipeline: Fitted scikit-learn pipeline.
        df: Raw DataFrame for this split.
        feature_names: Column names for the transformed output.
        target_col: Name of the target column.

    Returns:
        DataFrame with transformed features and the target column.
    """
    x_transformed = pipeline.transform(df)
    result = pd.DataFrame(x_transformed, columns=feature_names)
    result = add_interaction_features(result)
    result[target_col] = df[target_col].values
    return result


def main(config_path: str) -> None:
    """Run the full feature engineering pipeline.

    Fits the pipeline on the training split, then transforms all splits.

    Args:
        config_path: Path to the YAML config file.
    """
    config = load_config(config_path)

    raw_dir = Path(config["data"]["raw_dir"])
    processed_dir = Path(config["data"]["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)

    numerical_cols = config["features"]["numerical"]
    categorical_cols = config["features"]["categorical"]
    target_col = config["features"]["target"]

    # Load raw splits
    train_df = pd.read_parquet(raw_dir / "train.parquet")
    val_df = pd.read_parquet(raw_dir / "val.parquet")
    test_df = pd.read_parquet(raw_dir / "test.parquet")

    logger.info(
        "Loaded splits: train=%d, val=%d, test=%d",
        len(train_df),
        len(val_df),
        len(test_df),
    )

    # Build and fit the pipeline on training data only
    pipeline = build_feature_pipeline(numerical_cols, categorical_cols)
    pipeline.fit(train_df[numerical_cols + categorical_cols])

    feature_names = get_feature_names(pipeline, numerical_cols, categorical_cols)

    # Transform all splits
    train_processed = transform_split(pipeline, train_df, feature_names, target_col)
    val_processed = transform_split(pipeline, val_df, feature_names, target_col)
    test_processed = transform_split(pipeline, test_df, feature_names, target_col)

    # Save processed splits
    train_processed.to_parquet(processed_dir / "train.parquet", index=False)
    val_processed.to_parquet(processed_dir / "val.parquet", index=False)
    test_processed.to_parquet(processed_dir / "test.parquet", index=False)

    # Save the fitted pipeline for later use
    joblib.dump(pipeline, processed_dir / "feature_pipeline.joblib")

    logger.info(
        "Feature engineering complete. Output shape: %s",
        train_processed.shape,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run feature engineering pipeline")
    parser.add_argument(
        "--config", type=str, required=True, help="Path to the YAML config file"
    )
    args = parser.parse_args()
    main(args.config)
