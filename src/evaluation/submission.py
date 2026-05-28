"""
Kaggle Submission Pipeline
============================
Generates properly formatted submission.csv from model predictions.
"""
import os
import pandas as pd
import numpy as np
from datetime import datetime

from src.utils.logger import get_logger

logger = get_logger(__name__)


def generate_submission(
    test_df: pd.DataFrame,
    predictions: np.ndarray,
    save_dir: str = "outputs/submissions",
    tag: str = None,
) -> str:
    """
    Build and save a Kaggle-formatted submission file.

    Args:
        test_df:     Test DataFrame with 'id' column
        predictions: Model predictions (clipped to ≥ 0)
        save_dir:    Directory to save submission
        tag:         Optional name tag for the file

    Returns:
        Path to saved submission CSV
    """
    os.makedirs(save_dir, exist_ok=True)

    predictions = np.clip(predictions, 0, None)

    submission = pd.DataFrame({
        "id": test_df["id"],
        "sales": predictions,
    })

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag_str = f"_{tag}" if tag else ""
    filename = f"submission{tag_str}_{timestamp}.csv"
    path = os.path.join(save_dir, filename)

    submission.to_csv(path, index=False)

    logger.info(f"Submission saved: {path}")
    logger.info(f"  Shape:    {submission.shape}")
    logger.info(f"  Sales min: {submission['sales'].min():.4f}")
    logger.info(f"  Sales max: {submission['sales'].max():.4f}")
    logger.info(f"  Sales mean: {submission['sales'].mean():.4f}")
    logger.info(f"  Negative predictions: {(submission['sales'] < 0).sum()}")

    return path


def validate_submission(submission_path: str, sample_submission_path: str = None) -> bool:
    """
    Validate submission file format.

    Checks:
      - Required columns present
      - No missing values
      - No negative predictions
      - Correct row count (if sample provided)
    """
    sub = pd.read_csv(submission_path)

    issues = []
    if "id" not in sub.columns:
        issues.append("Missing 'id' column")
    if "sales" not in sub.columns:
        issues.append("Missing 'sales' column")
    if sub["sales"].isna().any():
        issues.append(f"{sub['sales'].isna().sum()} NaN sales values")
    if (sub["sales"] < 0).any():
        issues.append(f"{(sub['sales'] < 0).sum()} negative predictions (will be clipped by Kaggle)")

    if sample_submission_path and os.path.exists(sample_submission_path):
        sample = pd.read_csv(sample_submission_path)
        if len(sub) != len(sample):
            issues.append(f"Row count mismatch: {len(sub)} vs expected {len(sample)}")

    if issues:
        for issue in issues:
            logger.warning(f"[Submission] ⚠ {issue}")
        return False

    logger.info("[Submission] Validation passed")
    return True
