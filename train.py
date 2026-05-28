"""
Main Training Pipeline
========================
Orchestrates the full end-to-end forecasting pipeline:

  1. Load & merge all data sources
  2. Feature engineering
  3. Time-series cross-validation
  4. Baseline model evaluation
  5. LightGBM + XGBoost + CatBoost training
  6. Ensemble blending
  7. SHAP explainability
  8. Error analysis
  9. Kaggle submission generation

All experiments tracked via MLflow.

Usage:
    python train.py [--config configs/config.yaml] [--data-dir data/]
"""
import argparse
import os
import sys
import numpy as np
import pandas as pd
import mlflow
import mlflow.lightgbm
import random

from src.utils.config_loader import load_config
from src.utils.logger import get_logger
from src.utils.metrics import compute_all_metrics
from src.ingestion.data_loader import build_master_dataframe
from src.feature_engineering.feature_builder import build_features, get_feature_columns
from src.validation.time_series_cv import ExpandingWindowCV, plot_validation_splits
from src.models.baseline import run_all_baselines
from src.models.lightgbm_model import LightGBMForecaster
from src.models.xgboost_model import XGBoostForecaster
from src.models.catboost_model import CatBoostForecaster
from src.models.ensemble import blend_predictions
from src.evaluation.error_analysis import run_full_error_analysis
from src.evaluation.submission import generate_submission, validate_submission
from src.explainability.shap_analysis import run_shap_analysis

logger = get_logger(__name__)


def set_seeds(seed: int) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def parse_args():
    parser = argparse.ArgumentParser(description="Grocery Sales Forecasting Pipeline")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--data-dir", default="data/")
    parser.add_argument("--skip-baselines", action="store_true")
    parser.add_argument("--skip-shap", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    set_seeds(cfg["project"]["random_seed"])

    logger.info("=" * 70)
    logger.info("GROCERY SALES FORECASTING PIPELINE - START")
    logger.info("=" * 70)

    # ------------------------------------------------------------------ #
    # 1. MLflow setup
    # ------------------------------------------------------------------ #
    mlflow.set_tracking_uri(cfg["paths"]["mlflow_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])

    with mlflow.start_run(run_name="full_pipeline"):
        mlflow.log_param("project_version", cfg["project"]["version"])
        mlflow.log_artifact(args.config)

        # ------------------------------------------------------------------ #
        # 2. Data loading & merging
        # ------------------------------------------------------------------ #
        logger.info("\n[STEP 1] Loading & merging data sources...")
        train_raw, test_raw = build_master_dataframe(args.data_dir)
        mlflow.log_metric("train_rows_raw", len(train_raw))

        # ------------------------------------------------------------------ #
        # 3. Feature engineering
        # ------------------------------------------------------------------ #
        logger.info("\n[STEP 2] Feature engineering...")
        train_fe = build_features(train_raw, is_train=True)
        test_with_sales = test_raw.copy()
        test_with_sales["sales"] = np.nan
        recent_cutoff = train_raw["date"].max() - pd.Timedelta(days=60)
        recent_history = train_raw[train_raw["date"] >= recent_cutoff].copy()
        combined_for_test = pd.concat([recent_history, test_with_sales], ignore_index=True)
        combined_test_fe = build_features(combined_for_test, is_train=False)
        test_fe = combined_test_fe[combined_test_fe["id"].isin(test_raw["id"])].copy()

        feature_cols = get_feature_columns(train_fe)
        logger.info(f"Total features: {len(feature_cols)}")
        mlflow.log_metric("n_features", len(feature_cols))

        # ------------------------------------------------------------------ #
        # 4. Validation setup
        # ------------------------------------------------------------------ #
        logger.info("\n[STEP 3] Setting up time-series cross-validation...")
        cv = ExpandingWindowCV(
            n_splits=cfg["validation"]["n_splits"],
            val_size_days=cfg["validation"]["val_size_days"],
            gap_days=cfg["validation"]["gap_days"],
        )

        plot_validation_splits(
            train_fe, cv,
            save_path=os.path.join(cfg["paths"]["plots_dir"], "cv_splits.png"),
        )

        # Use the fold closest to the Kaggle test window for validation.
        splits = list(cv.split(train_fe))
        train_df, val_df, fold_num = splits[0]
        logger.info(
            f"Using fold {fold_num}: "
            f"train={len(train_df):,} rows, val={len(val_df):,} rows"
        )
        mlflow.log_metric("train_rows_final_fold", len(train_df))
        mlflow.log_metric("val_rows_final_fold", len(val_df))

        # ------------------------------------------------------------------ #
        # 5. Baselines
        # ------------------------------------------------------------------ #
        if not args.skip_baselines:
            logger.info("\n[STEP 4] Running baseline models...")
            baseline_results = run_all_baselines(train_df, val_df)
            for name, metrics in baseline_results.items():
                mlflow.log_metrics({f"baseline_{name}_{k}": v for k, v in metrics.items()})

        # ------------------------------------------------------------------ #
        # 6. Train individual models
        # ------------------------------------------------------------------ #
        logger.info("\n[STEP 5] Training LightGBM...")
        lgb_model = LightGBMForecaster(params=cfg["models"]["lightgbm"])
        lgb_model.fit(train_df, val_df, feature_cols)

        logger.info("\n[STEP 5b] Training XGBoost...")
        xgb_model = XGBoostForecaster(params=cfg["models"]["xgboost"])
        xgb_model.fit(train_df, val_df, feature_cols)

        logger.info("\n[STEP 5c] Training CatBoost...")
        cat_model = CatBoostForecaster(params=cfg["models"]["catboost"])
        cat_model.fit(train_df, val_df, feature_cols)

        if cfg.get("training", {}).get("final_retrain_full_history", False):
            logger.info("\n[STEP 5d] Re-training final models on full history for Kaggle submission...")
            lgb_model = LightGBMForecaster(params=cfg["models"]["lightgbm"])
            lgb_model.fit(train_fe, val_df, feature_cols, mlflow_run=False)

            xgb_model = XGBoostForecaster(params=cfg["models"]["xgboost"])
            xgb_model.fit(train_fe, val_df, feature_cols, mlflow_run=False)

            cat_model = CatBoostForecaster(params=cfg["models"]["catboost"])
            cat_model.fit(train_fe, val_df, feature_cols, mlflow_run=False)

        # Save models
        lgb_model.save(os.path.join(cfg["paths"]["models_dir"], "lgb_model.txt"))
        xgb_model.save(os.path.join(cfg["paths"]["models_dir"], "xgb_model.json"))
        cat_model.save(os.path.join(cfg["paths"]["models_dir"], "cat_model.cbm"))

        # ------------------------------------------------------------------ #
        # 7. Ensemble
        # ------------------------------------------------------------------ #
        logger.info("\n[STEP 6] Ensemble blending...")
        val_preds = {
            "lightgbm": lgb_model.predict(val_df),
            "xgboost": xgb_model.predict(val_df),
            "catboost": cat_model.predict(val_df),
        }
        test_preds_individual = {
            "lightgbm": lgb_model.predict(test_fe, ignore_missing=True),
            "xgboost": xgb_model.predict(test_fe, ignore_missing=True),
            "catboost": cat_model.predict(test_fe, ignore_missing=True),
        }

        ensemble_test_preds = blend_predictions(
            preds_dict=test_preds_individual,
            val_preds_dict=val_preds,
            y_val=val_df["sales"].values,
            method=cfg["ensemble"]["method"],
            manual_weights=cfg["ensemble"].get("weights"),
        )

        # ------------------------------------------------------------------ #
        # 8. Error analysis on validation set
        # ------------------------------------------------------------------ #
        logger.info("\n[STEP 7] Error analysis...")
        val_df = val_df.copy()
        val_df["pred"] = blend_predictions(
            preds_dict=val_preds,
            val_preds_dict=val_preds,
            y_val=val_df["sales"].values,
        )
        analysis_results = run_full_error_analysis(val_df, save_dir=cfg["paths"]["plots_dir"])
        mlflow.log_metrics({f"final_{k}": v for k, v in analysis_results["overall_metrics"].items()})
        mlflow.log_artifacts(cfg["paths"]["plots_dir"], artifact_path="plots")

        # ------------------------------------------------------------------ #
        # 9. SHAP explainability
        # ------------------------------------------------------------------ #
        if not args.skip_shap:
            logger.info("\n[STEP 8] SHAP explainability...")
            shap_df = run_shap_analysis(
                lgb_model, val_df, feature_cols,
                model_type="lightgbm",
                save_dir=cfg["paths"]["plots_dir"],
                sample_size=cfg["explainability"]["shap_sample_size"],
            )
            shap_df.to_csv(os.path.join(cfg["paths"]["plots_dir"], "shap_importance.csv"), index=False)

        # ------------------------------------------------------------------ #
        # 10. Kaggle submission
        # ------------------------------------------------------------------ #
        logger.info("\n[STEP 9] Generating Kaggle submission...")
        sub_path = generate_submission(
            test_df=test_fe,
            predictions=ensemble_test_preds,
            save_dir=cfg["paths"]["submissions_dir"],
            tag="ensemble_lgb_xgb_cat",
        )
        validate_submission(sub_path)
        mlflow.log_artifact(sub_path, artifact_path="submission")

        logger.info("\n" + "=" * 70)
        logger.info("PIPELINE COMPLETE")
        logger.info(f"Submission saved: {sub_path}")
        logger.info("=" * 70)

    return sub_path


if __name__ == "__main__":
    main()
