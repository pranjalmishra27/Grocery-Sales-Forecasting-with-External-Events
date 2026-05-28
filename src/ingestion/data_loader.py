"""
Data Ingestion Layer
====================
Loads, validates, and merges all Kaggle dataset files into a unified
forecasting-ready DataFrame.

Files handled:
  - train.csv / test.csv
  - holidays_events.csv
  - oil.csv
  - stores.csv
  - transactions.csv
"""
import os
from typing import Optional

import numpy as np
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Individual loaders
# ---------------------------------------------------------------------------

def load_train(data_dir: str) -> pd.DataFrame:
    """Load and type-cast train.csv."""
    path = os.path.join(data_dir, "train.csv")
    logger.info(f"Loading train data from {path}")
    df = pd.read_csv(path, parse_dates=["date"], dtype={"store_nbr": "int8"})
    df["sales"] = df["sales"].astype("float32")
    df["onpromotion"] = df["onpromotion"].fillna(0).astype("int16")
    logger.info(f"Train shape: {df.shape} | date range: {df.date.min()} -> {df.date.max()}")
    return df


def load_test(data_dir: str) -> pd.DataFrame:
    """Load and type-cast test.csv."""
    path = os.path.join(data_dir, "test.csv")
    logger.info(f"Loading test data from {path}")
    df = pd.read_csv(path, parse_dates=["date"], dtype={"store_nbr": "int8"})
    df["onpromotion"] = df["onpromotion"].fillna(0).astype("int16")
    logger.info(f"Test shape: {df.shape} | date range: {df.date.min()} -> {df.date.max()}")
    return df


def load_holidays(data_dir: str) -> pd.DataFrame:
    """Load holidays_events.csv and engineer flags."""
    path = os.path.join(data_dir, "holidays_events.csv")
    logger.info(f"Loading holidays from {path}")
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.rename(columns={"type": "holiday_type", "locale": "holiday_locale",
                             "locale_name": "holiday_locale_name", "description": "holiday_desc",
                             "transferred": "holiday_transferred"})
    logger.info(f"Holidays shape: {df.shape}")
    return df


def load_oil(data_dir: str) -> pd.DataFrame:
    """Load oil.csv and forward-fill missing prices."""
    path = os.path.join(data_dir, "oil.csv")
    logger.info(f"Loading oil prices from {path}")
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.rename(columns={"dcoilwtico": "oil_price"})
    # Fill missing trading days
    full_dates = pd.DataFrame({"date": pd.date_range(df.date.min(), df.date.max())})
    df = full_dates.merge(df, on="date", how="left")
    df["oil_price"] = df["oil_price"].ffill().bfill()
    logger.info(f"Oil shape after fill: {df.shape} | missing: {df.oil_price.isna().sum()}")
    return df


def load_stores(data_dir: str) -> pd.DataFrame:
    """Load stores.csv with metadata."""
    path = os.path.join(data_dir, "stores.csv")
    logger.info(f"Loading stores metadata from {path}")
    df = pd.read_csv(path)
    logger.info(f"Stores shape: {df.shape}")
    return df


def load_transactions(data_dir: str) -> pd.DataFrame:
    """Load transactions.csv."""
    path = os.path.join(data_dir, "transactions.csv")
    logger.info(f"Loading transactions from {path}")
    df = pd.read_csv(path, parse_dates=["date"])
    logger.info(f"Transactions shape: {df.shape}")
    return df


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

def validate_schema(df: pd.DataFrame, required_cols: list, name: str) -> None:
    """Assert required columns are present."""
    missing = set(required_cols) - set(df.columns)
    if missing:
        raise ValueError(f"[{name}] Missing columns: {missing}")
    logger.info(f"[{name}] Schema OK")


def log_missing(df: pd.DataFrame, name: str) -> None:
    """Log missing value statistics."""
    miss = df.isnull().sum()
    miss = miss[miss > 0]
    if miss.empty:
        logger.info(f"[{name}] No missing values")
    else:
        logger.warning(f"[{name}] Missing values:\n{miss.to_string()}")


# ---------------------------------------------------------------------------
# Holiday feature engineering (applied during merge)
# ---------------------------------------------------------------------------

def engineer_holiday_features(df: pd.DataFrame, holidays: pd.DataFrame) -> pd.DataFrame:
    """
    Merge holiday flags into the main DataFrame.

    Creates:
      - is_holiday          : any holiday on this date
      - is_national_holiday : national scope holidays
      - is_local_holiday    : local scope holidays
      - is_transferred      : transferred holiday flag
      - holiday_before      : holiday tomorrow
      - holiday_after       : holiday yesterday
    """
    national = (
        holidays[holidays["holiday_locale"] == "National"]
        .groupby("date")
        .agg(is_national_holiday=("holiday_type", "count"))
        .reset_index()
    )
    national["is_national_holiday"] = 1

    local = (
        holidays[holidays["holiday_locale"] == "Local"]
        .groupby("date")
        .agg(is_local_holiday=("holiday_type", "count"))
        .reset_index()
    )
    local["is_local_holiday"] = 1

    transferred = (
        holidays[holidays["holiday_transferred"] == True]
        .groupby("date")
        .size()
        .reset_index(name="is_transferred")
    )

    df = df.merge(national[["date", "is_national_holiday"]], on="date", how="left")
    df = df.merge(local[["date", "is_local_holiday"]], on="date", how="left")
    df = df.merge(transferred[["date", "is_transferred"]], on="date", how="left")

    for col in ["is_national_holiday", "is_local_holiday", "is_transferred"]:
        df[col] = df[col].fillna(0).astype("int8")

    df["is_holiday"] = ((df["is_national_holiday"] + df["is_local_holiday"]) > 0).astype("int8")

    # Lead/lag holiday indicators
    holiday_dates = set(holidays["date"].dt.normalize())
    df["holiday_before"] = df["date"].shift(-1).isin(holiday_dates).astype("int8")
    df["holiday_after"] = df["date"].shift(1).isin(holiday_dates).astype("int8")

    return df


# ---------------------------------------------------------------------------
# Master merge
# ---------------------------------------------------------------------------

def build_master_dataframe(data_dir: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load all raw files, validate, and merge into train/test DataFrames.

    Returns:
        train_df, test_df  — both enriched with external features
    """
    # Load
    train = load_train(data_dir)
    test = load_test(data_dir)
    holidays = load_holidays(data_dir)
    oil = load_oil(data_dir)
    stores = load_stores(data_dir)
    transactions = load_transactions(data_dir)

    # Validate
    validate_schema(train, ["date", "store_nbr", "family", "sales", "onpromotion"], "train")
    validate_schema(test, ["date", "store_nbr", "family", "onpromotion"], "test")

    # Log missing
    for name, df in [("train", train), ("test", test), ("oil", oil)]:
        log_missing(df, name)

    # Keep int16: Kaggle promotion counts can exceed int8's 127 max.
    train["onpromotion"] = train["onpromotion"].astype("int16")
    test["onpromotion"] = test["onpromotion"].astype("int16")

    def enrich(df: pd.DataFrame) -> pd.DataFrame:
        df = df.merge(oil, on="date", how="left")
        df = df.merge(stores, on="store_nbr", how="left")
        df = df.merge(transactions, on=["date", "store_nbr"], how="left")
        df = engineer_holiday_features(df, holidays)
        return df

    train = enrich(train)
    test = enrich(test)

    logger.info(f"Master train shape: {train.shape}")
    logger.info(f"Master test shape:  {test.shape}")

    return train, test
