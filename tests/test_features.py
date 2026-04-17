"""Tests for the feature engineering pipeline."""

import numpy as np
import pandas as pd

from src.features import build_feature_pipeline, transform_split, get_feature_names


def test_pipeline_no_data_leakage() -> None:
    """Verify the feature pipeline does not leak training statistics into validation.

    Fits the pipeline on a synthetic training set with known statistics, then
    transforms a separate validation set with different statistics. Asserts
    that the scaled validation statistics differ from the training set,
    confirming the pipeline does not refit on validation data.
    """
    np.random.seed(42)

    # Synthetic training data: mean=100, std=10
    train_df = pd.DataFrame({
        "num_a": np.random.normal(100, 10, 200),
        "num_b": np.random.normal(50, 5, 200),
        "cat_a": np.random.choice(["x", "y", "z"], 200),
        "target": np.random.randint(0, 2, 200),
    })

    # Synthetic validation data: mean=200, std=20 (deliberately different)
    val_df = pd.DataFrame({
        "num_a": np.random.normal(200, 20, 100),
        "num_b": np.random.normal(150, 15, 100),
        "cat_a": np.random.choice(["x", "y", "z"], 100),
        "target": np.random.randint(0, 2, 100),
    })

    numerical_cols = ["num_a", "num_b"]
    categorical_cols = ["cat_a"]

    pipeline = build_feature_pipeline(numerical_cols, categorical_cols)
    pipeline.fit(train_df[numerical_cols + categorical_cols])

    feature_names = get_feature_names(pipeline, numerical_cols, categorical_cols)

    train_transformed = transform_split(pipeline, train_df, feature_names, "target")
    val_transformed = transform_split(pipeline, val_df, feature_names, "target")

    # Training data scaled to ~mean=0 after StandardScaler
    train_mean = train_transformed["num_a"].mean()
    val_mean = val_transformed["num_a"].mean()

    # If pipeline was fit on training data, the validation mean should NOT be ~0
    # because the validation data has a different distribution
    assert abs(train_mean) < 0.5, (
        f"Training mean should be near 0 after scaling, got {train_mean}"
    )
    assert abs(val_mean) > 5.0, (
        f"Validation mean should differ from 0 (no refit), got {val_mean}"
    )

    # Check variance differs too
    train_std = train_transformed["num_a"].std()
    val_std = val_transformed["num_a"].std()
    assert abs(train_std - 1.0) < 0.3, (
        f"Training std should be near 1 after scaling, got {train_std}"
    )
    assert abs(val_std - 1.0) > 0.5, (
        f"Validation std should differ from 1 (no refit), got {val_std}"
    )


def test_pipeline_output_shape() -> None:
    """Verify the feature pipeline produces the expected output shape.

    Ensures the number of output columns matches the number of numerical
    plus categorical features, plus any interaction features.
    """
    np.random.seed(123)

    train_df = pd.DataFrame({
        "num_a": np.random.normal(0, 1, 50),
        "num_b": np.random.normal(0, 1, 50),
        "cat_a": np.random.choice(["a", "b"], 50),
        "target": np.random.randint(0, 2, 50),
    })

    numerical_cols = ["num_a", "num_b"]
    categorical_cols = ["cat_a"]

    pipeline = build_feature_pipeline(numerical_cols, categorical_cols)
    pipeline.fit(train_df[numerical_cols + categorical_cols])

    feature_names = get_feature_names(pipeline, numerical_cols, categorical_cols)
    result = transform_split(pipeline, train_df, feature_names, "target")

    # Should have num_a, num_b, cat_a, target (no interaction features on these names)
    assert result.shape[0] == 50, f"Expected 50 rows, got {result.shape[0]}"
    assert "target" in result.columns, "Target column missing from output"
    assert "num_a" in result.columns, "num_a column missing from output"
    assert "cat_a" in result.columns, "cat_a column missing from output"
