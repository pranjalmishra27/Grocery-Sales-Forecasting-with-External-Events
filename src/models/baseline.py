"""
Baseline Models
===============
Simple forecasting baselines to establish a performance floor
before introducing advanced ML models.

Baselines:
  - NaiveForecaster      : last observed value
  - MovingAverageForecaster : rolling mean
  - LinearRegressionForecaster
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

from src.utils.logger import get_logger
from src.utils.metrics import compute_all_metrics

logger = get_logger(__name__)


class NaiveForecaster:
    """Predicts tomorrow's sales = today's sales (last value carry-forward)."""

    name = "naive"

    def fit(self, train_df: pd.DataFrame) -> "NaiveForecaster":
        self._last_sales = (
            train_df.groupby(["store_nbr", "family"])["sales"].last().to_dict()
        )
        return self

    def predict(self, test_df: pd.DataFrame) -> np.ndarray:
        preds = test_df.apply(
            lambda r: self._last_sales.get((r["store_nbr"], r["family"]), 0.0), axis=1
        )
        return np.clip(preds.values, 0, None)

    def evaluate(self, val_df: pd.DataFrame, train_df: pd.DataFrame) -> dict:
        self.fit(train_df)
        preds = self.predict(val_df)
        metrics = compute_all_metrics(val_df["sales"].values, preds)
        logger.info(f"[{self.name}] {metrics}")
        return metrics


class MovingAverageForecaster:
    """Predicts sales using the rolling mean over the last `window` days."""

    name = "moving_average"

    def __init__(self, window: int = 7):
        self.window = window
        self._rolling_means = {}

    def fit(self, train_df: pd.DataFrame) -> "MovingAverageForecaster":
        self._rolling_means = (
            train_df.sort_values("date")
            .groupby(["store_nbr", "family"])["sales"]
            .apply(lambda x: x.rolling(self.window, min_periods=1).mean().iloc[-1])
            .to_dict()
        )
        return self

    def predict(self, test_df: pd.DataFrame) -> np.ndarray:
        preds = test_df.apply(
            lambda r: self._rolling_means.get((r["store_nbr"], r["family"]), 0.0), axis=1
        )
        return np.clip(preds.values, 0, None)

    def evaluate(self, val_df: pd.DataFrame, train_df: pd.DataFrame) -> dict:
        self.fit(train_df)
        preds = self.predict(val_df)
        metrics = compute_all_metrics(val_df["sales"].values, preds)
        logger.info(f"[{self.name}(w={self.window})] {metrics}")
        return metrics


class LinearRegressionForecaster:
    """
    Linear regression baseline using calendar + promotion features only
    (no lags, so it can predict without historical context).
    """

    name = "linear_regression"

    FEATURES = [
        "dayofweek", "month", "year", "quarter", "is_weekend",
        "onpromotion", "is_holiday", "is_national_holiday",
    ]

    def __init__(self):
        self.model = LinearRegression()
        self.scaler = StandardScaler()
        self._feature_cols = None

    def _get_features(self, df: pd.DataFrame) -> pd.DataFrame:
        cols = [c for c in self.FEATURES if c in df.columns]
        self._feature_cols = cols
        return df[cols].fillna(0)

    def fit(self, train_df: pd.DataFrame) -> "LinearRegressionForecaster":
        X = self._get_features(train_df)
        y = np.log1p(train_df["sales"].clip(0))
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y)
        return self

    def predict(self, test_df: pd.DataFrame) -> np.ndarray:
        X = test_df[self._feature_cols].fillna(0)
        X_scaled = self.scaler.transform(X)
        return np.expm1(self.model.predict(X_scaled)).clip(0)

    def evaluate(self, val_df: pd.DataFrame, train_df: pd.DataFrame) -> dict:
        self.fit(train_df)
        preds = self.predict(val_df)
        metrics = compute_all_metrics(val_df["sales"].values, preds)
        logger.info(f"[{self.name}] {metrics}")
        return metrics


def run_all_baselines(
    train_df: pd.DataFrame, val_df: pd.DataFrame
) -> dict:
    """Run all baselines and return a dict of {model_name: metrics}."""
    results = {}
    baselines = [
        NaiveForecaster(),
        MovingAverageForecaster(window=7),
        MovingAverageForecaster(window=28),
        LinearRegressionForecaster(),
    ]
    for b in baselines:
        key = b.name if not hasattr(b, "window") else f"{b.name}_w{b.window}"
        results[key] = b.evaluate(val_df, train_df)
    return results
