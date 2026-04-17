"""Download, validate, and split the Telco Customer Churn dataset."""

import argparse
import logging
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

EXPECTED_COLUMNS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
    "Churn",
]


def load_config(config_path: str) -> dict[str, Any]:
    """Load the YAML configuration file.

    Args:
        config_path: Path to the YAML config file.

    Returns:
        Dictionary containing configuration values.
    """
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def download_dataset() -> pd.DataFrame:
    """Download the Telco Customer Churn dataset.

    Attempts HuggingFace Datasets first, falls back to direct CSV download.

    Returns:
        DataFrame containing the raw dataset.
    """
    try:
        from datasets import load_dataset

        logger.info("Downloading dataset from HuggingFace...")
        ds = load_dataset("scikit-learn/churn-prediction", split="train")
        df = ds.to_pandas()
        logger.info("Dataset downloaded from HuggingFace: %d rows", len(df))
        return df
    except Exception as e:
        logger.warning("HuggingFace download failed (%s), trying CSV fallback...", e)
        url = (
            "https://raw.githubusercontent.com/dsrscientist/dataset1/"
            "master/telecom_churn.csv"
        )
        df = pd.read_csv(url)
        logger.info("Dataset downloaded from CSV fallback: %d rows", len(df))
        return df


def validate_schema(df: pd.DataFrame, expected_columns: list[str]) -> pd.DataFrame:
    """Validate that the DataFrame contains all expected columns.

    Renames columns to match the expected schema if a compatible mapping
    can be found. Handles common variations in column naming.

    Args:
        df: Raw DataFrame to validate.
        expected_columns: List of expected column names.

    Returns:
        DataFrame with validated and standardized column names.

    Raises:
        ValueError: If required columns are missing after standardization.
    """
    df = df.copy()

    # Drop customerID if present (not a feature)
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    # Build a case-insensitive mapping for column matching
    existing_lower = {c.lower().replace("_", "").replace(" ", ""): c for c in df.columns}
    rename_map = {}
    for expected in expected_columns:
        key = expected.lower().replace("_", "").replace(" ", "")
        if expected not in df.columns and key in existing_lower:
            rename_map[existing_lower[key]] = expected

    if rename_map:
        df = df.rename(columns=rename_map)

    missing = set(expected_columns) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns after standardization: {missing}")

    logger.info("Schema validation passed with %d columns", len(expected_columns))
    return df[expected_columns]


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the raw dataset by handling missing values and type conversions.

    Args:
        df: DataFrame with validated schema.

    Returns:
        Cleaned DataFrame ready for splitting.
    """
    df = df.copy()

    # TotalCharges can have whitespace strings representing missing values
    if df["TotalCharges"].dtype == object:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # Fill missing TotalCharges with 0 (new customers with tenure=0)
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)

    # Encode Churn as binary integer
    if df["Churn"].dtype == object:
        df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0, "True": 1, "False": 0})
    elif df["Churn"].dtype == bool:
        df["Churn"] = df["Churn"].astype(int)

    df["Churn"] = df["Churn"].astype(int)

    logger.info(
        "Data cleaned: %d rows, churn rate %.1f%%",
        len(df),
        df["Churn"].mean() * 100,
    )
    return df


def split_and_save(
    df: pd.DataFrame,
    raw_dir: Path,
    test_size: float,
    val_size: float,
    random_seed: int,
) -> None:
    """Split the dataset into train/validation/test and save as parquet.

    Uses stratified sampling to preserve the churn rate across splits.

    Args:
        df: Cleaned DataFrame.
        raw_dir: Directory to save the parquet splits.
        test_size: Fraction of data for the test set.
        val_size: Fraction of data for the validation set.
        random_seed: Random seed for reproducibility.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)

    target = df["Churn"]

    # First split: separate test set
    train_val, test = train_test_split(
        df, test_size=test_size, random_state=random_seed, stratify=target
    )

    # Second split: separate validation from training
    val_fraction = val_size / (1.0 - test_size)
    train, val = train_test_split(
        train_val,
        test_size=val_fraction,
        random_state=random_seed,
        stratify=train_val["Churn"],
    )

    train.to_parquet(raw_dir / "train.parquet", index=False)
    val.to_parquet(raw_dir / "val.parquet", index=False)
    test.to_parquet(raw_dir / "test.parquet", index=False)

    logger.info(
        "Splits saved: train=%d, val=%d, test=%d",
        len(train),
        len(val),
        len(test),
    )


def main(config_path: str) -> None:
    """Run the full ingestion pipeline.

    Args:
        config_path: Path to the YAML config file.
    """
    config = load_config(config_path)

    df = download_dataset()
    df = validate_schema(df, EXPECTED_COLUMNS)
    df = clean_data(df)

    split_and_save(
        df=df,
        raw_dir=Path(config["data"]["raw_dir"]),
        test_size=config["data"]["test_size"],
        val_size=config["data"]["val_size"],
        random_seed=config["data"]["random_seed"],
    )
    logger.info("Ingestion pipeline complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest and split the churn dataset")
    parser.add_argument(
        "--config", type=str, required=True, help="Path to the YAML config file"
    )
    args = parser.parse_args()
    main(args.config)
