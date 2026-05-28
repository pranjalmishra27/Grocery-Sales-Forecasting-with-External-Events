"""
LightGBM Forecasting Model
============================
Wraps LightGBM with:
  - RMSLE-optimised training (log1p target)
  - Early stopping
  - MLflow logging
  - SHAP-ready feature importance
"""
import os
import pickle
import numpy as np
import pandas as pd
import lightgbm as lgb
import mlflow

from src.utils.logger import get_logger
from src.utils.metrics import compute_all_metrics, lgb_rmsle

logger = get_logger(__name__)


class LightGBMForecaster:
    """LightGBM wrapper with time-series best practices."""

    name = "lightgbm"

    DEFAULT_PARAMS = {
        "objective": "regression_l2",
        "metric": "rmse",
        "n_estimators": 2000,
        "learning_rate": 0.05,
        "num_leaves": 127,
        "max_depth": -1,
        "min_child_samples": 20,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "reg_alpha": 0.1,
        "reg_lambda": 0.1,
        "verbose": -1,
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
    ) -> "LightGBMForecaster":
        """
        Train LightGBM on log1p(sales) to optimise RMSLE.
        Applies early stopping against the validation set.
        """
        self.feature_cols = feature_cols

        X_train = train_df[feature_cols].fillna(-999)
        y_train = np.log1p(train_df["sales"].clip(0))
        X_val = val_df[feature_cols].fillna(-999)
        y_val = np.log1p(val_df["sales"].clip(0))

        lgb_train = lgb.Dataset(X_train, label=y_train, feature_name=feature_cols)
        lgb_val = lgb.Dataset(X_val, label=y_val, reference=lgb_train)

        early_stopping_cb = lgb.early_stopping(
            stopping_rounds=self.params.pop("early_stopping_rounds", 100), verbose=True
        )
        log_eval_cb = lgb.log_evaluation(period=200)

        callbacks = [early_stopping_cb, log_eval_cb]

        lgb_params = {k: v for k, v in self.params.items() if k != "n_estimators"}

        logger.info(f"[LightGBM] Training with {len(feature_cols)} features on {len(train_df):,} rows...")

        self.model = lgb.train(
            lgb_params,
            lgb_train,
            num_boost_round=self.params.get("n_estimators", 2000),
            valid_sets=[lgb_val],
            callbacks=callbacks,
        )

        self.feature_importances_ = pd.Series(
            self.model.feature_importance(importance_type="gain"),
            index=feature_cols,
        ).sort_values(ascending=False)

        # Evaluate
        val_preds = self.predict(val_df)
        metrics = compute_all_metrics(val_df["sales"].values, val_preds)
        logger.info(f"[LightGBM] Val metrics: {metrics}")

        if mlflow_run and mlflow.active_run():
            mlflow.log_params({f"lgb_{k}": v for k, v in lgb_params.items()})
            mlflow.log_metrics({f"lgb_val_{k}": v for k, v in metrics.items()})

        return self

    def predict(self, df: pd.DataFrame, ignore_missing: bool = False) -> np.ndarray:
        """Predict sales (inverse log1p transform applied automatically)."""
        if ignore_missing:
            df = df.copy()
            for col in self.feature_cols:
                if col not in df.columns:
                    df[col] = np.nan
        X = df[self.feature_cols].fillna(-999)
        log_preds = self.model.predict(X, num_iteration=self.model.best_iteration)
        return np.expm1(log_preds).clip(0)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.model.save_model(path)
        logger.info(f"[LightGBM] Model saved to {path}")

    def load(self, path: str) -> "LightGBMForecaster":
        self.model = lgb.Booster(model_file=path)
        logger.info(f"[LightGBM] Model loaded from {path}")
        return self
