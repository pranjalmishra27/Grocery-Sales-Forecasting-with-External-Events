"""
CatBoost Forecasting Model
============================
CatBoost excels at handling categorical features natively and
is often the strongest single model for tabular grocery sales data.
"""
import os
import numpy as np
import pandas as pd
import mlflow

from src.utils.logger import get_logger
from src.utils.metrics import compute_all_metrics

logger = get_logger(__name__)


class CatBoostForecaster:
    """CatBoost wrapper for time-series grocery sales forecasting."""

    name = "catboost"

    DEFAULT_PARAMS = {
        "iterations": 2000,
        "learning_rate": 0.05,
        "depth": 8,
        "l2_leaf_reg": 3,
        "random_seed": 42,
        "loss_function": "RMSE",
        "eval_metric": "RMSE",
        "thread_count": -1,
        "verbose": 0,
    }

    def __init__(self, params: dict = None):
        self.params = {**self.DEFAULT_PARAMS, **(params or {})}
        self.model = None
        self.feature_cols = None
        self.feature_importances_ = None

    def fit(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        feature_cols: list,
        mlflow_run: bool = True,
    ) -> "CatBoostForecaster":
        try:
            from catboost import CatBoostRegressor, Pool
        except ImportError:
            logger.error("CatBoost not installed. Run: pip install catboost")
            raise

        self.feature_cols = feature_cols

        X_train = train_df[feature_cols].fillna(-999)
        y_train = np.log1p(train_df["sales"].clip(0))
        X_val = val_df[feature_cols].fillna(-999)
        y_val = np.log1p(val_df["sales"].clip(0))

        early_stopping = self.params.pop("early_stopping_rounds", 100)

        train_pool = Pool(X_train, y_train)
        val_pool = Pool(X_val, y_val)

        self.model = CatBoostRegressor(**self.params, early_stopping_rounds=early_stopping)

        logger.info(f"[CatBoost] Training on {len(train_df):,} rows with {len(feature_cols)} features...")

        self.model.fit(
            train_pool,
            eval_set=val_pool,
            verbose=200,
        )

        self.feature_importances_ = pd.Series(
            self.model.get_feature_importance(),
            index=feature_cols,
        ).sort_values(ascending=False)

        val_preds = self.predict(val_df)
        metrics = compute_all_metrics(val_df["sales"].values, val_preds)
        logger.info(f"[CatBoost] Val metrics: {metrics}")

        if mlflow_run and mlflow.active_run():
            mlflow.log_metrics({f"cat_val_{k}": v for k, v in metrics.items()})

        return self

    def predict(self, df: pd.DataFrame, ignore_missing: bool = False) -> np.ndarray:
        if ignore_missing:
            df = df.copy()
            for col in self.feature_cols:
                if col not in df.columns:
                    df[col] = np.nan
        X = df[self.feature_cols].fillna(-999)
        log_preds = self.model.predict(X)
        return np.expm1(log_preds).clip(0)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.model.save_model(path)
        logger.info(f"[CatBoost] Model saved to {path}")

    def load(self, path: str) -> "CatBoostForecaster":
        from catboost import CatBoostRegressor
        self.model = CatBoostRegressor()
        self.model.load_model(path)
        return self
