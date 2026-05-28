"""
Evaluation & Error Analysis Module
=====================================
Produces:
  - Global metric summary
  - Per-store performance breakdown
  - Per-family performance breakdown
  - Holiday / promotion failure analysis
  - Residual plots
  - Error distribution plots
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from src.utils.logger import get_logger
from src.utils.metrics import compute_all_metrics, per_group_metrics

logger = get_logger(__name__)

sns.set_style("whitegrid")
PALETTE = "RdYlGn_r"


# ---------------------------------------------------------------------------
# Summary report
# ---------------------------------------------------------------------------

def generate_metrics_report(
    val_df: pd.DataFrame,
    pred_col: str = "pred",
    true_col: str = "sales",
    save_dir: str = "outputs/plots",
) -> dict:
    """Print and return overall metrics."""
    metrics = compute_all_metrics(val_df[true_col].values, val_df[pred_col].values)
    logger.info("=" * 60)
    logger.info("OVERALL VALIDATION METRICS")
    for k, v in metrics.items():
        logger.info(f"  {k.upper():>8}: {v:.5f}")
    logger.info("=" * 60)
    return metrics


# ---------------------------------------------------------------------------
# Per-group breakdowns
# ---------------------------------------------------------------------------

def store_level_analysis(
    val_df: pd.DataFrame,
    pred_col: str = "pred",
    true_col: str = "sales",
    top_n: int = 20,
    save_dir: str = "outputs/plots",
) -> pd.DataFrame:
    """Compute and plot per-store RMSLE."""
    store_metrics = per_group_metrics(val_df, true_col, pred_col, "store_nbr")
    logger.info(f"Top {top_n} worst-performing stores:\n{store_metrics.head(top_n).to_string()}")

    fig, ax = plt.subplots(figsize=(12, 6))
    top = store_metrics.head(top_n)
    bars = ax.barh(top["store_nbr"].astype(str), top["rmsle"], color=sns.color_palette("Reds_r", top_n))
    ax.set_xlabel("RMSLE")
    ax.set_title(f"Top {top_n} Worst-Performing Stores by RMSLE")
    ax.invert_yaxis()
    plt.tight_layout()

    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, "store_rmsle.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Store RMSLE plot saved: {path}")

    return store_metrics


def family_level_analysis(
    val_df: pd.DataFrame,
    pred_col: str = "pred",
    true_col: str = "sales",
    save_dir: str = "outputs/plots",
) -> pd.DataFrame:
    """Compute and plot per-product-family RMSLE."""
    fam_metrics = per_group_metrics(val_df, true_col, pred_col, "family")
    logger.info(f"Family-level metrics:\n{fam_metrics.to_string()}")

    fig, ax = plt.subplots(figsize=(14, 7))
    sns.barplot(data=fam_metrics, x="rmsle", y="family", palette="Reds_r", ax=ax)
    ax.set_title("Product Family RMSLE")
    ax.set_xlabel("RMSLE")
    plt.tight_layout()

    path = os.path.join(save_dir, "family_rmsle.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return fam_metrics


# ---------------------------------------------------------------------------
# Holiday & promotion analysis
# ---------------------------------------------------------------------------

def holiday_promotion_analysis(
    val_df: pd.DataFrame,
    pred_col: str = "pred",
    true_col: str = "sales",
    save_dir: str = "outputs/plots",
) -> None:
    """Compare model error on holiday vs non-holiday days."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Holiday
    for ax, flag, label in zip(
        axes,
        ["is_holiday", "onpromotion"],
        ["Holiday Status", "Promotion Status"],
    ):
        if flag not in val_df.columns:
            continue
        groups = val_df.groupby(flag).apply(
            lambda g: compute_all_metrics(g[true_col].values, g[pred_col].values)["rmsle"]
        ).reset_index()
        groups.columns = [flag, "rmsle"]
        groups[flag] = groups[flag].map({0: "No", 1: "Yes"})
        sns.barplot(data=groups, x=flag, y="rmsle", palette=["#4CAF50", "#F44336"], ax=ax)
        ax.set_title(f"RMSLE by {label}")
        ax.set_xlabel(label)
        ax.set_ylabel("RMSLE")

    plt.suptitle("Error Analysis: Holidays & Promotions", fontsize=13, y=1.02)
    plt.tight_layout()
    path = os.path.join(save_dir, "holiday_promo_errors.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Holiday/promo analysis saved: {path}")


# ---------------------------------------------------------------------------
# Residual analysis
# ---------------------------------------------------------------------------

def plot_residuals(
    val_df: pd.DataFrame,
    pred_col: str = "pred",
    true_col: str = "sales",
    save_dir: str = "outputs/plots",
) -> None:
    """Plot residuals: distribution, actual vs predicted, time series."""
    residuals = val_df[true_col].values - val_df[pred_col].values

    fig = plt.figure(figsize=(16, 10))
    gs = gridspec.GridSpec(2, 2, figure=fig)

    # 1. Residual distribution
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.hist(residuals, bins=100, color="#5C6BC0", edgecolor="white", linewidth=0.3)
    ax1.axvline(0, color="red", linestyle="--")
    ax1.set_title("Residual Distribution")
    ax1.set_xlabel("Residual (Actual - Predicted)")

    # 2. Actual vs predicted scatter
    ax2 = fig.add_subplot(gs[0, 1])
    sample = min(5000, len(val_df))
    idx = np.random.choice(len(val_df), sample, replace=False)
    ax2.scatter(val_df[true_col].values[idx], val_df[pred_col].values[idx],
                alpha=0.3, s=8, color="#26C6DA")
    lim = max(val_df[true_col].max(), val_df[pred_col].max())
    ax2.plot([0, lim], [0, lim], "r--", linewidth=1)
    ax2.set_title("Actual vs Predicted")
    ax2.set_xlabel("Actual Sales")
    ax2.set_ylabel("Predicted Sales")

    # 3. Residuals over time
    ax3 = fig.add_subplot(gs[1, :])
    daily = val_df.groupby("date").apply(
        lambda g: compute_all_metrics(g[true_col].values, g[pred_col].values)["rmsle"]
    )
    ax3.plot(daily.index, daily.values, color="#EF5350", linewidth=1.2)
    ax3.set_title("Daily RMSLE Over Validation Period")
    ax3.set_xlabel("Date")
    ax3.set_ylabel("RMSLE")

    plt.suptitle("Residual Analysis", fontsize=14, y=1.01)
    plt.tight_layout()

    path = os.path.join(save_dir, "residuals.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Residual plots saved: {path}")


def run_full_error_analysis(
    val_df: pd.DataFrame,
    pred_col: str = "pred",
    save_dir: str = "outputs/plots",
) -> dict:
    """Run all error analysis functions and return results."""
    os.makedirs(save_dir, exist_ok=True)
    metrics = generate_metrics_report(val_df, pred_col=pred_col, save_dir=save_dir)
    store_metrics = store_level_analysis(val_df, pred_col=pred_col, save_dir=save_dir)
    fam_metrics = family_level_analysis(val_df, pred_col=pred_col, save_dir=save_dir)
    holiday_promotion_analysis(val_df, pred_col=pred_col, save_dir=save_dir)
    plot_residuals(val_df, pred_col=pred_col, save_dir=save_dir)
    return {
        "overall_metrics": metrics,
        "store_metrics": store_metrics,
        "family_metrics": fam_metrics,
    }
