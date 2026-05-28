import os
import argparse
import pandas as pd
import numpy as np
import random
import mlflow

from src.utils.config_loader import load_config
from src.utils.logger import get_logger
from src.ingestion.data_loader import build_master_dataframe
from src.feature_engineering.feature_builder import build_features, get_feature_columns
from src.models.lightgbm_model import LightGBMForecaster
from src.models.xgboost_model import XGBoostForecaster
from src.models.catboost_model import CatBoostForecaster
from src.evaluation.submission import generate_submission, validate_submission
from src.models.ensemble import WeightedEnsemble

logger = get_logger(__name__)

def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

def main():
    parser = argparse.ArgumentParser(description="Resume Inference for Grocery Sales")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--data-dir", default="data/")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seeds(cfg["project"]["random_seed"])

    logger.info("=" * 70)
    logger.info("ITERATIVE INFERENCE PIPELINE (FIXED LAG LEAK)")
    logger.info("=" * 70)

    # 1. Load Data
    logger.info("\n[STEP 1] Loading models...")
    train_raw, test_raw = build_master_dataframe(args.data_dir)
    
    # We only need the last ~60 days of train for lag/rolling features to propagate to test
    last_date = train_raw["date"].max()
    cutoff_date = last_date - pd.Timedelta(days=60)
    train_recent = train_raw[train_raw["date"] >= cutoff_date].copy()
    
    if "sales" not in test_raw.columns:
        test_raw["sales"] = np.nan
    test_raw["sales"] = test_raw["sales"].astype("float64")
        
    combined_raw = pd.concat([train_recent, test_raw], ignore_index=True)
    
    # Dummy feature building to get the feature columns
    dummy_fe = build_features(combined_raw.copy(), is_train=False)
    feature_cols = get_feature_columns(dummy_fe)

    lgb_model = LightGBMForecaster()
    lgb_model.load(os.path.join(cfg["paths"]["models_dir"], "lgb_model.txt"))
    lgb_model.feature_cols = feature_cols

    xgb_model = XGBoostForecaster()
    xgb_model.load(os.path.join(cfg["paths"]["models_dir"], "xgb_model.json"))
    xgb_model.feature_cols = feature_cols

    cat_model = CatBoostForecaster()
    cat_model.load(os.path.join(cfg["paths"]["models_dir"], "cat_model.cbm"))
    cat_model.feature_cols = feature_cols

    manual_weights = cfg["ensemble"].get("weights")
    if manual_weights is None:
        manual_weights = {"lightgbm": 0.33, "xgboost": 0.33, "catboost": 0.34}
    ens = WeightedEnsemble(weights=manual_weights)

    logger.info("\n[STEP 2] Starting iterative daily prediction...")
    test_dates = sorted(test_raw["date"].unique())
    
    for current_date in test_dates:
        logger.info(f"Predicting for date: {current_date}")
        
        # 1. Build features up to current date
        # (We only need to engineer features on the history + current date to speed things up)
        current_data_mask = combined_raw["date"] <= current_date
        current_combined = combined_raw[current_data_mask].copy()
        
        fe_df = build_features(current_combined, is_train=False)
        
        # 2. Extract strictly the current date to predict
        day_test_fe = fe_df[fe_df["date"] == current_date].copy()
        
        # Ensure we have the same structure
        if len(day_test_fe) == 0:
            continue
            
        # 3. Predict for current date
        preds_dict = {
            "lightgbm": lgb_model.predict(day_test_fe),
            "xgboost": xgb_model.predict(day_test_fe),
            "catboost": cat_model.predict(day_test_fe),
        }
        day_preds = ens.predict(preds_dict)
        
        # 4. Insert predictions back into combined_raw so tomorrow's lags have data!
        # We match by store_nbr and family
        for i, row in day_test_fe.iterrows():
            store = row["store_nbr"]
            family_enc = row["family"]
            
            # Since family was label encoded in fe_df, we need to locate it safely.
            # Instead of relying on iterating fe_df, we can just match store/id back to combined_raw
            # Because we know the order of day_test_fe is deterministically sorted by store_nbr, family:
            pass
            
        # Wait, the safest way to map the predictions back is by 'id'
        day_test_fe["pred_sales"] = day_preds
        # mapping via 'id'
        pred_map = day_test_fe.set_index("id")["pred_sales"].to_dict()
        
        # update combined_raw
        mask = combined_raw["date"] == current_date
        combined_raw.loc[mask, "sales"] = combined_raw.loc[mask, "id"].map(pred_map).astype("float64")

    logger.info("\n[STEP 3] Preparing final submission...")
    # Extract only the test rows
    final_test = combined_raw[combined_raw["date"] > last_date].copy()
    
    # Sort strictly by ID for Kaggle
    final_test = final_test.sort_values("id").reset_index(drop=True)
    
    sub_path = generate_submission(
        test_df=final_test,
        predictions=final_test["sales"].values,
        save_dir=cfg["paths"]["submissions_dir"],
        tag="iterative_ensemble_fixed",
    )
    validate_submission(sub_path)

    logger.info("\n" + "=" * 70)
    logger.info("ITERATIVE INFERENCE COMPLETE")
    logger.info(f"Submission saved: {sub_path}")
    logger.info("=" * 70)

if __name__ == "__main__":
    main()
