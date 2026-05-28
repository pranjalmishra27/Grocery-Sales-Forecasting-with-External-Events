"""
Exploratory Data Analysis (EDA)
=================================
Comprehensive analysis of the Corporacion Favorita dataset.

Run this script to generate all EDA plots before training.

Usage:
    python notebooks/eda.py --data-dir data/
"""
import argparse
import os
import sys

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.ingestion.data_loader import build_master_dataframe
from src.utils.logger import get_logger

logger = get_logger(__name__)
SAVE_DIR = "outputs/plots/eda"
os.makedirs(SAVE_DIR, exist_ok=True)
sns.set_theme(style="whitegrid", palette="muted")


def plot_sales_trend(train: pd.DataFrame) -> None:
    """Daily total sales trend."""
    daily = train.groupby("date")["sales"].sum().reset_index()
    fig, ax = plt.subplots(figsize=(16, 5))
    ax.plot(daily["date"], daily["sales"], linewidth=0.8, color="#1E88E5")
    ax.fill_between(daily["date"], daily["sales"], alpha=0.15, color="#1E88E5")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    plt.xticks(rotation=45)
    ax.set_title("Total Daily Sales — All Stores & Families", fontsize=13)
    ax.set_xlabel("Date"); ax.set_ylabel("Total Sales")
    plt.tight_layout()
    plt.savefig(f"{SAVE_DIR}/sales_trend.png", dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Sales trend plot saved ✓")


def plot_store_analysis(train: pd.DataFrame) -> None:
    """Store-level sales distribution."""
    store_sales = train.groupby("store_nbr")["sales"].sum().sort_values(ascending=False)
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))

    axes[0].bar(store_sales.index.astype(str), store_sales.values, color=sns.color_palette("Blues_r", len(store_sales)))
    axes[0].set_title("Total Sales by Store"); axes[0].set_xlabel("Store"); axes[0].set_ylabel("Total Sales")
    axes[0].tick_params(axis="x", rotation=90)

    monthly = train.groupby([train["date"].dt.to_period("M"), "store_nbr"])["sales"].sum().unstack("store_nbr")
    top_stores = store_sales.head(10).index
    monthly[top_stores].plot(ax=axes[1], linewidth=1)
    axes[1].set_title("Monthly Sales — Top 10 Stores"); axes[1].set_xlabel("Month"); axes[1].set_ylabel("Sales")
    axes[1].legend(title="Store", bbox_to_anchor=(1.05, 1))

    plt.tight_layout()
    plt.savefig(f"{SAVE_DIR}/store_analysis.png", dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Store analysis saved ✓")


def plot_family_analysis(train: pd.DataFrame) -> None:
    """Product family sales breakdown."""
    fam_sales = train.groupby("family")["sales"].sum().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(14, 6))
    sns.barplot(x=fam_sales.values, y=fam_sales.index, palette="viridis", ax=ax)
    ax.set_title("Total Sales by Product Family")
    ax.set_xlabel("Total Sales")
    plt.tight_layout()
    plt.savefig(f"{SAVE_DIR}/family_analysis.png", dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Family analysis saved ✓")


def plot_promotion_impact(train: pd.DataFrame) -> None:
    """Compare sales on promotion vs no-promotion days."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    promo_avg = train.groupby("onpromotion")["sales"].mean()
    axes[0].bar(["No Promo", "On Promo"], promo_avg.values, color=["#EF5350", "#66BB6A"])
    axes[0].set_title("Average Sales: Promo vs No Promo"); axes[0].set_ylabel("Average Sales")

    # Promotion trend over time
    promo_daily = train.groupby(["date", "onpromotion"])["sales"].mean().reset_index()
    for promo, grp in promo_daily.groupby("onpromotion"):
        label = "On Promo" if promo else "No Promo"
        axes[1].plot(grp["date"], grp["sales"].rolling(30).mean(), label=label, linewidth=1.5)
    axes[1].set_title("30-Day Rolling Sales by Promotion Status")
    axes[1].legend(); axes[1].set_xlabel("Date"); axes[1].set_ylabel("Sales")
    plt.tight_layout()
    plt.savefig(f"{SAVE_DIR}/promotion_impact.png", dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Promotion impact saved ✓")


def plot_oil_correlation(train: pd.DataFrame) -> None:
    """Oil price correlation with sales."""
    if "oil_price" not in train.columns:
        return
    daily = train.groupby("date").agg(total_sales=("sales", "sum"), oil_price=("oil_price", "mean")).reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].scatter(daily["oil_price"], daily["total_sales"], alpha=0.3, s=10, c="#FF7043")
    axes[0].set_xlabel("Oil Price (USD/barrel)"); axes[0].set_ylabel("Total Sales")
    axes[0].set_title("Oil Price vs Total Sales")
    corr = daily[["oil_price", "total_sales"]].corr().iloc[0, 1]
    axes[0].text(0.05, 0.95, f"Pearson r = {corr:.3f}", transform=axes[0].transAxes, fontsize=10)

    ax2 = daily.plot(x="date", y=["oil_price"], ax=axes[1], color="orange", linewidth=1, legend=False)
    ax3 = axes[1].twinx()
    ax3.plot(daily["date"], daily["total_sales"], color="#42A5F5", linewidth=0.8, alpha=0.7)
    axes[1].set_ylabel("Oil Price", color="orange"); ax3.set_ylabel("Total Sales", color="#42A5F5")
    axes[1].set_title("Oil Price and Sales Over Time")
    plt.tight_layout()
    plt.savefig(f"{SAVE_DIR}/oil_correlation.png", dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Oil correlation saved ✓")


def plot_seasonal_patterns(train: pd.DataFrame) -> None:
    """Weekly and monthly seasonal patterns."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    dow_avg = train.groupby(train["date"].dt.dayofweek)["sales"].mean()
    day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    axes[0].bar(day_names, dow_avg.values, color=sns.color_palette("Set2"))
    axes[0].set_title("Average Sales by Day of Week"); axes[0].set_ylabel("Avg Sales")

    month_avg = train.groupby(train["date"].dt.month)["sales"].mean()
    month_names = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
    axes[1].bar(month_names, month_avg.values, color=sns.color_palette("Set3"))
    axes[1].set_title("Average Sales by Month"); axes[1].set_ylabel("Avg Sales")
    plt.tight_layout()
    plt.savefig(f"{SAVE_DIR}/seasonal_patterns.png", dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Seasonal patterns saved ✓")


def run_eda(data_dir: str = "data/") -> None:
    logger.info("Starting EDA...")
    train, _ = build_master_dataframe(data_dir)

    # Add useful derived columns for EDA
    train["date"] = pd.to_datetime(train["date"])

    plot_sales_trend(train)
    plot_store_analysis(train)
    plot_family_analysis(train)
    plot_promotion_impact(train)
    plot_oil_correlation(train)
    plot_seasonal_patterns(train)

    logger.info(f"\nEDA complete ✓ — All plots saved to {SAVE_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/")
    args = parser.parse_args()
    run_eda(args.data_dir)
