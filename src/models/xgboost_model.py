"""
XGBoost Forecasting Model
==========================
Wraps XGBoost with RMSLE-optimised training on log1p target.
"""
import os
import numpy as np
import pandas as pd
import xgboost as xgb
import mlflow

from src.utils.logger import get_logger
from src.utils.metrics import compute_all_metrics

logger = get_logger(__name__)


class XGBoostForecaster:
    """XGBoost wrapper optimised for time-series grocery sales forecasting."""

    name = "xgboost"

    DEFAULT_PARAMS = {
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "n_estimators": 2000,
        "learning_rate": 0.05,
        "max_depth": 8,
        "min_child_weight": 5,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 0.1,
        "tree_method": "hist",
        "random_state": 42,
        "n_jobs": -1,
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
    ) -> "XGBoostForecaster":
        self.feature_cols = feature_cols

        X_train = train_df[feature_cols].fillna(-999)
        y_train = np.log1p(train_df["sales"].clip(0))
        X_val = val_df[feature_cols].fillna(-999)
        y_val = np.log1p(val_df["sales"].clip(0))

        early_stopping = self.params.pop("early_stopping_rounds", 100)

        model_params = {k: v for k, v in self.params.items() if k not in ["eval_metric"]}

        self.model = xgb.XGBRegressor(
            **model_params,
            early_stopping_rounds=early_stopping,
        )

        logger.info(f"[XGBoost] Training on {len(train_df):,} rows with {len(feature_cols)} features...")

        self.model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=200,
        )

        self.feature_importances_ = pd.Series(
            self.model.feature_importances_,
            index=feature_cols,
        ).sort_values(ascending=False)

        val_preds = self.predict(val_df)
        metrics = compute_all_metrics(val_df["sales"].values, val_preds)
        logger.info(f"[XGBoost] Val metrics: {metrics}")

        if mlflow_run and mlflow.active_run():
            mlflow.log_metrics({f"xgb_val_{k}": v for k, v in metrics.items()})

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
        logger.info(f"[XGBoost] Model saved to {path}")

    def load(self, path: str) -> "XGBoostForecaster":
        self.model = xgb.XGBRegressor()
        self.model.load_model(path)
        return self
