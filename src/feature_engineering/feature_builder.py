"""
Feature Engineering Module
===========================
Generates all forecasting features:
  - Lag features
  - Rolling statistics
  - Calendar features
  - Promotion features
  - Store/family encodings
  - Cyclical (sin/cos) seasonality
  - Oil price features
  - Transaction features
"""
import numpy as np
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)

LAG_DAYS = [1, 7, 14, 28]
ROLLING_WINDOWS = [7, 14, 28]


# ---------------------------------------------------------------------------
# Calendar features
# ---------------------------------------------------------------------------

def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add date-derived calendar features."""
    logger.info("Adding calendar features...")
    df["dayofweek"] = df["date"].dt.dayofweek.astype("int8")
    df["month"] = df["date"].dt.month.astype("int8")
    df["year"] = df["date"].dt.year.astype("int16")
    df["quarter"] = df["date"].dt.quarter.astype("int8")
    df["weekofyear"] = df["date"].dt.isocalendar().week.astype("int8")
    df["dayofyear"] = df["date"].dt.dayofyear.astype("int16")
    df["is_weekend"] = (df["dayofweek"] >= 5).astype("int8")
    df["is_month_start"] = df["date"].dt.is_month_start.astype("int8")
    df["is_month_end"] = df["date"].dt.is_month_end.astype("int8")
    df["day"] = df["date"].dt.day.astype("int8")

    # Cyclical encoding to capture periodicity
    df["sin_dayofweek"] = np.sin(2 * np.pi * df["dayofweek"] / 7).astype("float32")
    df["cos_dayofweek"] = np.cos(2 * np.pi * df["dayofweek"] / 7).astype("float32")
    df["sin_month"] = np.sin(2 * np.pi * df["month"] / 12).astype("float32")
    df["cos_month"] = np.cos(2 * np.pi * df["month"] / 12).astype("float32")
    df["sin_dayofyear"] = np.sin(2 * np.pi * df["dayofyear"] / 365).astype("float32")
    df["cos_dayofyear"] = np.cos(2 * np.pi * df["dayofyear"] / 365).astype("float32")

    logger.info("Calendar features added")
    return df


# ---------------------------------------------------------------------------
# Promotion features
# ---------------------------------------------------------------------------

def add_promotion_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add promotion-derived features per store/family."""
    logger.info("Adding promotion features...")
    df = df.sort_values(["store_nbr", "family", "date"])

    grp = df.groupby(["store_nbr", "family"])
    promo_shifted = grp["onpromotion"].shift(1)

    # Rolling promotion rate
    for w in [7, 14, 28]:
        df[f"promo_rolling_{w}d"] = (
            promo_shifted.groupby([df["store_nbr"], df["family"]])
            .rolling(w, min_periods=1)
            .mean()
            .reset_index(level=[0, 1], drop=True)
            .astype("float32")
        )

    # Consecutive promotion days (streak)
    df["promo_streak"] = (
        grp["onpromotion"]
        .transform(lambda x: x.groupby((x != x.shift()).cumsum()).cumcount() + 1)
        * df["onpromotion"]
    ).astype("int16")

    logger.info("Promotion features added")
    return df


# ---------------------------------------------------------------------------
# Lag & rolling features (core time-series features)
# ---------------------------------------------------------------------------

def add_lag_features(df: pd.DataFrame, lag_days: list = LAG_DAYS) -> pd.DataFrame:
    """
    Add lag features grouped by store + family.

    IMPORTANT: Uses shift(1) minimum so no same-day leakage.
    The smallest lag (1) reflects yesterday's sales.
    """
    logger.info(f"Adding lag features for days={lag_days}...")
    if "sales" not in df.columns:
        logger.info("Skipping lag features: 'sales' column missing (test set).")
        return df
    
    df = df.sort_values(["store_nbr", "family", "date"])
    grp = df.groupby(["store_nbr", "family"])["sales"]

    for lag in lag_days:
        df[f"lag_{lag}d"] = grp.shift(lag).astype("float32")

    logger.info("Lag features added")
    return df


def add_rolling_features(df: pd.DataFrame, windows: list = ROLLING_WINDOWS) -> pd.DataFrame:
    """Add rolling mean, median, std, min, max features."""
    logger.info(f"Adding rolling features for windows={windows}...")
    if "sales" not in df.columns:
        logger.info("Skipping rolling features: 'sales' column missing (test set).")
        return df

    df = df.sort_values(["store_nbr", "family", "date"])
    grp = df.groupby(["store_nbr", "family"])["sales"]
    shifted = grp.shift(1)

    for w in windows:
        rolling = shifted.groupby([df["store_nbr"], df["family"]]).rolling(w, min_periods=1)
        df[f"rolling_mean_{w}d"] = rolling.mean().reset_index(level=[0, 1], drop=True).astype("float32")
        df[f"rolling_median_{w}d"] = rolling.median().reset_index(level=[0, 1], drop=True).astype("float32")
        df[f"rolling_std_{w}d"] = rolling.std().reset_index(level=[0, 1], drop=True).astype("float32")
        df[f"rolling_min_{w}d"] = rolling.min().reset_index(level=[0, 1], drop=True).astype("float32")
        df[f"rolling_max_{w}d"] = rolling.max().reset_index(level=[0, 1], drop=True).astype("float32")

    logger.info("Rolling features added")
    return df


# ---------------------------------------------------------------------------
# Oil price features
# ---------------------------------------------------------------------------

def add_oil_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add oil price lag and rolling features."""
    logger.info("Adding oil price features...")
    df = df.sort_values("date")
    grp = df.groupby(["store_nbr", "family"])["oil_price"]
    shifted = grp.shift(1)
    df["oil_lag_1d"] = shifted.astype("float32")
    df["oil_rolling_7d"] = (
        shifted.groupby([df["store_nbr"], df["family"]])
        .rolling(7, min_periods=1).mean()
        .reset_index(level=[0, 1], drop=True)
        .astype("float32")
    )
    df["oil_rolling_28d"] = (
        shifted.groupby([df["store_nbr"], df["family"]])
        .rolling(28, min_periods=1).mean()
        .reset_index(level=[0, 1], drop=True)
        .astype("float32")
    )
    logger.info("Oil features added")
    return df


# ---------------------------------------------------------------------------
# Transaction features
# ---------------------------------------------------------------------------

def add_transaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add transaction lag/rolling features."""
    logger.info("Adding transaction features...")
    if "transactions" not in df.columns:
        logger.warning("No transactions column found - skipping.")
        return df

    missing_txn = df["transactions"].isna()
    if missing_txn.any():
        logger.info(f"Imputing {missing_txn.sum():,} missing transaction rows...")
        history = df.loc[~missing_txn, ["store_nbr", "dayofweek", "transactions"]].copy()
        store_dow_median = history.groupby(["store_nbr", "dayofweek"])["transactions"].median()
        store_median = history.groupby("store_nbr")["transactions"].median()
        global_median = float(history["transactions"].median())

        lookup_index = pd.MultiIndex.from_frame(df.loc[missing_txn, ["store_nbr", "dayofweek"]])
        imputed = pd.Series(store_dow_median.reindex(lookup_index).to_numpy(), index=df.index[missing_txn])
        imputed = imputed.fillna(df.loc[missing_txn, "store_nbr"].map(store_median))
        df.loc[missing_txn, "transactions"] = imputed.fillna(global_median)

    df["transactions"] = df["transactions"].fillna(0).astype("float32")
    grp = df.groupby(["store_nbr", "family"])["transactions"]
    shifted = grp.shift(1)
    df["txn_lag_1d"] = shifted.astype("float32")
    df["txn_rolling_7d"] = (
        shifted.groupby([df["store_nbr"], df["family"]])
        .rolling(7, min_periods=1).mean()
        .reset_index(level=[0, 1], drop=True)
        .astype("float32")
    )
    logger.info("Transaction features added")
    return df


# ---------------------------------------------------------------------------
# Store / family encodings
# ---------------------------------------------------------------------------

def add_store_family_encodings(df: pd.DataFrame) -> pd.DataFrame:
    """
    Label-encode store type, cluster, city, state, and family.
    These become integer codes that tree models handle natively.
    """
    logger.info("Encoding store/family categorical features...")
    cat_cols = ["family", "type", "cluster", "city", "state"]
    for col in cat_cols:
        if col in df.columns:
            df[col] = df[col].astype("category").cat.codes.astype("int16")
    logger.info("Categorical encodings done")
    return df


# ---------------------------------------------------------------------------
# Master feature engineering pipeline
# ---------------------------------------------------------------------------

def build_features(df: pd.DataFrame, is_train: bool = True) -> pd.DataFrame:
    """
    Apply the full feature engineering pipeline.

    Args:
        df:        DataFrame with merged raw + external data
        is_train:  Whether this is training data (controls some logs)

    Returns:
        Feature-rich DataFrame
    """
    logger.info(f"Starting feature engineering (is_train={is_train}) | shape={df.shape}")

    df = add_calendar_features(df)
    df = add_promotion_features(df)
    df = add_lag_features(df)
    df = add_rolling_features(df)
    df = add_oil_features(df)
    df = add_transaction_features(df)
    df = add_store_family_encodings(df)

    # Drop rows with NaNs from lag/rolling (only in training, not in test)
    if is_train:
        n_before = len(df)
        df = df.dropna(subset=[f"lag_{LAG_DAYS[-1]}d"])
        logger.info(f"Dropped {n_before - len(df)} rows with lag NaNs | remaining: {len(df)}")

    logger.info(f"Feature engineering complete | final shape={df.shape}")
    return df


def get_feature_columns(df: pd.DataFrame) -> list:
    """Return list of feature columns (excluding target, ids, and dates)."""
    exclude = {"id", "date", "sales"}
    return [c for c in df.columns if c not in exclude]
