"""
Explainability Module — SHAP Analysis
=======================================
Generates:
  - Global SHAP feature importance (beeswarm + bar)
  - Partial dependence plots for top features
  - Holiday / promotion SHAP impact analysis
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

from src.utils.logger import get_logger

logger = get_logger(__name__)


def compute_shap_values(
    model,
    df: pd.DataFrame,
    feature_cols: list,
    sample_size: int = 1000,
    model_type: str = "lightgbm",
) -> tuple:
    """
    Compute SHAP values for a sample of the dataset.

    Args:
        model:       Trained model object (LGB / XGB / CatBoost)
        df:          DataFrame with feature columns
        feature_cols: Feature column names
        sample_size: Number of rows to sample for SHAP (speeds up computation)
        model_type:  "lightgbm", "xgboost", or "catboost"

    Returns:
        (shap_values np.ndarray, shap_sample_df, explainer)
    """
    logger.info(f"Computing SHAP values (sample={sample_size}, model={model_type})...")

    sample = df[feature_cols].fillna(-999).sample(
        min(sample_size, len(df)), random_state=42
    )

    if model_type == "lightgbm":
        explainer = shap.TreeExplainer(model.model)
    elif model_type == "xgboost":
        explainer = shap.TreeExplainer(model.model)
    elif model_type == "catboost":
        explainer = shap.TreeExplainer(model.model)
    else:
        raise ValueError(f"Unsupported model type: {model_type}")

    shap_values = explainer.shap_values(sample)
    logger.info(f"SHAP values computed ✓ | shape={shap_values.shape}")
    return shap_values, sample, explainer


def plot_shap_summary(
    shap_values: np.ndarray,
    sample_df: pd.DataFrame,
    save_dir: str = "outputs/plots",
    top_n: int = 30,
) -> None:
    """Generate SHAP beeswarm (summary) and bar plots."""
    os.makedirs(save_dir, exist_ok=True)

    # Beeswarm plot
    plt.figure(figsize=(12, 10))
    shap.summary_plot(
        shap_values, sample_df,
        max_display=top_n,
        show=False,
        plot_size=(12, 10),
    )
    plt.title("SHAP Feature Impact — Top Features", fontsize=13, pad=20)
    plt.tight_layout()
    path = os.path.join(save_dir, "shap_beeswarm.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"SHAP beeswarm saved: {path}")

    # Bar plot (mean |SHAP|)
    plt.figure(figsize=(12, 8))
    shap.summary_plot(
        shap_values, sample_df,
        plot_type="bar",
        max_display=top_n,
        show=False,
    )
    plt.title("SHAP Mean Feature Importance", fontsize=13)
    plt.tight_layout()
    path = os.path.join(save_dir, "shap_bar.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"SHAP bar plot saved: {path}")


def plot_shap_dependence(
    shap_values: np.ndarray,
    sample_df: pd.DataFrame,
    features: list,
    save_dir: str = "outputs/plots",
) -> None:
    """Generate SHAP dependence plots for specified features."""
    os.makedirs(save_dir, exist_ok=True)

    for feat in features:
        if feat not in sample_df.columns:
            continue
        fig, ax = plt.subplots(figsize=(8, 5))
        feat_idx = list(sample_df.columns).index(feat)
        shap.dependence_plot(
            feat_idx,
            shap_values,
            sample_df,
            ax=ax,
            show=False,
        )
        ax.set_title(f"SHAP Dependence: {feat}")
        plt.tight_layout()
        path = os.path.join(save_dir, f"shap_dep_{feat}.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
    logger.info(f"SHAP dependence plots saved to {save_dir}")


def run_shap_analysis(
    model,
    val_df: pd.DataFrame,
    feature_cols: list,
    model_type: str = "lightgbm",
    save_dir: str = "outputs/plots",
    sample_size: int = 1000,
) -> pd.DataFrame:
    """
    Full SHAP pipeline: compute + plot summary + dependence plots.

    Returns:
        DataFrame of mean |SHAP| per feature (sorted by importance)
    """
    shap_values, sample_df, _ = compute_shap_values(
        model, val_df, feature_cols, sample_size, model_type
    )
    plot_shap_summary(shap_values, sample_df, save_dir)

    # Dependence plots for top 5 features
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    feature_importance = pd.Series(mean_abs_shap, index=feature_cols).sort_values(ascending=False)
    top_features = feature_importance.head(5).index.tolist()

    # Add key business features if present
    business_feats = ["onpromotion", "is_holiday", "oil_price", "lag_7d", "rolling_mean_7d"]
    for f in business_feats:
        if f in feature_cols and f not in top_features:
            top_features.append(f)

    plot_shap_dependence(shap_values, sample_df, top_features[:8], save_dir)

    logger.info("SHAP analysis complete ✓")
    return feature_importance.reset_index().rename(columns={"index": "feature", 0: "mean_abs_shap"})
