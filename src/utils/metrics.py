"""
Evaluation metrics for time-series forecasting.
"""
import numpy as np
import pandas as pd


def rmsle(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Log Error (Kaggle metric)."""
    y_pred = np.clip(y_pred, 0, None)
    return np.sqrt(np.mean((np.log1p(y_true) - np.log1p(y_pred)) ** 2))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error."""
    return np.sqrt(np.mean((y_true - y_pred) ** 2))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error."""
    return np.mean(np.abs(y_true - y_pred))


def mape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-8) -> float:
    """Mean Absolute Percentage Error."""
    mask = np.abs(y_true) > eps
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def compute_all_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute all evaluation metrics and return as dict."""
    y_pred = np.clip(y_pred, 0, None)
    return {
        "rmsle": rmsle(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "mape": mape(y_true, y_pred),
    }


def lgb_rmsle(y_true, y_pred):
    """LightGBM custom eval function for RMSLE."""
    score = rmsle(y_true, y_pred)
    return "rmsle", score, False


def per_group_metrics(
    df: pd.DataFrame,
    y_true_col: str,
    y_pred_col: str,
    group_col: str,
) -> pd.DataFrame:
    """Compute RMSLE per group (store, family, etc.)."""
    records = []
    for grp, sub in df.groupby(group_col):
        metrics = compute_all_metrics(sub[y_true_col].values, sub[y_pred_col].values)
        metrics[group_col] = grp
        records.append(metrics)
    return pd.DataFrame(records).sort_values("rmsle", ascending=False).reset_index(drop=True)
