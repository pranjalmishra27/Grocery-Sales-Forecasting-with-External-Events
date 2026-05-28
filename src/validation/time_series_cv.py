"""
Validation Module — Time-Series Cross-Validation
==================================================
Implements proper temporal validation strategies to prevent
future data leakage.

Strategies:
  - ExpandingWindowCV  : train on growing window, validate on next period
  - TimeSeriesSplitCV  : sklearn-compatible n-fold time split
"""
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from typing import Generator, Tuple

from src.utils.logger import get_logger

logger = get_logger(__name__)


class ExpandingWindowCV:
    """
    Expanding window cross-validation for time-series data.

    Each fold adds more historical data to the training set while
    validating on a fixed future window.

    Example (n_splits=4, val_days=30):
      Fold 1: Train [Jan→Jul]   Val [Aug]
      Fold 2: Train [Jan→Aug]   Val [Sep]
      Fold 3: Train [Jan→Sep]   Val [Oct]
      Fold 4: Train [Jan→Oct]   Val [Nov]
    """

    def __init__(
        self,
        n_splits: int = 5,
        val_size_days: int = 30,
        gap_days: int = 16,
        date_col: str = "date",
    ):
        """
        Args:
            n_splits:      Number of folds
            val_size_days: Validation window size (days)
            gap_days:      Gap between train end and val start (mimics Kaggle test gap)
            date_col:      Name of the date column in the DataFrame
        """
        self.n_splits = n_splits
        self.val_size_days = val_size_days
        self.gap_days = gap_days
        self.date_col = date_col

    def split(
        self, df: pd.DataFrame
    ) -> Generator[Tuple[pd.DataFrame, pd.DataFrame, int], None, None]:
        """
        Yield (train_df, val_df, fold_number) for each fold.

        The last fold's validation window sits closest to the test data.
        """
        dates = df[self.date_col].sort_values().unique()
        total_days = len(dates)

        # Reserve enough days for all folds
        min_train_days = total_days - (self.n_splits * (self.val_size_days + self.gap_days))
        if min_train_days < 30:
            raise ValueError(
                f"Not enough data for {self.n_splits} folds with val={self.val_size_days}, gap={self.gap_days}"
            )

        for fold in range(self.n_splits):
            # Fold 0 ends earliest, fold n-1 ends latest
            val_end_idx = total_days - fold * (self.val_size_days + self.gap_days) - 1
            val_start_idx = val_end_idx - self.val_size_days + 1
            train_end_idx = val_start_idx - self.gap_days - 1

            if train_end_idx < 0:
                logger.warning(f"Fold {fold+1}: insufficient train data, skipping.")
                continue

            train_end_date = dates[train_end_idx]
            val_start_date = dates[val_start_idx]
            val_end_date = dates[val_end_idx]

            train_mask = df[self.date_col] <= train_end_date
            val_mask = (df[self.date_col] >= val_start_date) & (df[self.date_col] <= val_end_date)

            train_df = df[train_mask].copy()
            val_df = df[val_mask].copy()

            logger.info(
                f"Fold {fold+1}/{self.n_splits} | "
                f"Train: {train_df[self.date_col].min().date()} -> {train_df[self.date_col].max().date()} "
                f"({len(train_df):,} rows) | "
                f"Val: {val_df[self.date_col].min().date()} -> {val_df[self.date_col].max().date()} "
                f"({len(val_df):,} rows)"
            )
            yield train_df, val_df, fold + 1


def plot_validation_splits(
    df: pd.DataFrame,
    cv: ExpandingWindowCV,
    date_col: str = "date",
    save_path: str = None,
) -> None:
    """
    Visualize the train-validation splits as a Gantt-like diagram.
    """
    splits = list(cv.split(df))
    n_folds = len(splits)

    fig, ax = plt.subplots(figsize=(14, max(4, n_folds * 1.2)))
    colors = {"train": "#2196F3", "val": "#FF5722", "gap": "#BDBDBD"}

    for i, (train_df, val_df, fold) in enumerate(splits):
        y = n_folds - i
        ax.barh(
            y,
            (train_df[date_col].max() - train_df[date_col].min()).days,
            left=train_df[date_col].min(),
            height=0.6,
            color=colors["train"],
            alpha=0.7,
            label="Train" if i == 0 else "",
        )
        ax.barh(
            y,
            (val_df[date_col].max() - val_df[date_col].min()).days,
            left=val_df[date_col].min(),
            height=0.6,
            color=colors["val"],
            alpha=0.9,
            label="Validation" if i == 0 else "",
        )
        ax.text(
            train_df[date_col].min(),
            y + 0.35,
            f"Fold {fold}",
            fontsize=9,
            va="bottom",
        )

    ax.set_xlabel("Date")
    ax.set_ylabel("Fold")
    ax.set_title("Expanding Window Cross-Validation Splits\n(Time-Aware - No Future Leakage)", fontsize=13)
    ax.legend(loc="lower right")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Validation split plot saved to {save_path}")
    plt.close()
