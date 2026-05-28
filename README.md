# Grocery Sales Forecasting - AI Solution Architect Assessment

**Competition:** Store Sales - Time Series Forecasting, Corporacion Favorita  
**Assessment:** Vanco AI Solution Architect Technical Assessment

Production-grade end-to-end ML forecasting system demonstrating AI solution architecture practices, proper time-series validation, advanced feature engineering, explainable AI, and reproducible experiment tracking.

---

## Architecture Overview

For a standalone architecture document with Mermaid diagrams, see [ARCHITECTURE_PIPELINE.md](ARCHITECTURE_PIPELINE.md).

```text
DATA SOURCES
train.csv | test.csv | holidays_events.csv | oil.csv | stores.csv | transactions.csv
        |
        v
INGESTION LAYER
Schema validation, type casting, missing-value handling, data merging
        |
        v
FEATURE ENGINEERING
Lag features, rolling stats, calendar/cyclical features, promotions,
holidays, oil prices, transactions, store/family encodings
        |
        v
TIME-SERIES VALIDATION
Expanding-window validation with a test-like forecast gap
        |
        v
MODEL LAYER
LightGBM | XGBoost | CatBoost
        |
        v
ENSEMBLE LAYER
Weighted average blending
        |
        v
EVALUATION, EXPLAINABILITY, SUBMISSION
Error analysis, SHAP-ready pipeline, Kaggle submission generation
        |
        v
MLFLOW TRACKING
Parameters, metrics, artifacts, plots, and submissions
```

---

## Repository Structure

```text
grocery_forecasting/
├── configs/
│   └── config.yaml
├── data/
│   └── README.md
├── notebooks/
│   └── eda.py
├── outputs/
│   ├── architecture_diagram.png
│   ├── plots/
│   ├── logs/
│   ├── models/
│   └── submissions/
├── src/
│   ├── ingestion/
│   │   └── data_loader.py
│   ├── feature_engineering/
│   │   └── feature_builder.py
│   ├── validation/
│   │   └── time_series_cv.py
│   ├── models/
│   │   ├── baseline.py
│   │   ├── lightgbm_model.py
│   │   ├── xgboost_model.py
│   │   ├── catboost_model.py
│   │   └── ensemble.py
│   ├── evaluation/
│   │   ├── error_analysis.py
│   │   └── submission.py
│   ├── explainability/
│   │   └── shap_analysis.py
│   └── utils/
│       ├── config_loader.py
│       ├── logger.py
│       └── metrics.py
├── train.py
├── resume_inference_iterative.py
├── requirements.txt
└── README.md
```

Generated files such as raw Kaggle CSVs, model binaries, logs, MLflow runs, CatBoost scratch files, and submission CSVs are ignored by Git.

---

## Quick Start

### 1. Create Environment

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Add Kaggle Data

Download the Kaggle Store Sales data and place these files in `data/`:

```text
train.csv
test.csv
sample_submission.csv
holidays_events.csv
oil.csv
stores.csv
transactions.csv
```

### 3. Run EDA

```bash
python notebooks/eda.py --data-dir data/
```

### 4. Train Full Pipeline

```bash
python train.py --config configs/config.yaml --data-dir data/ --skip-baselines --skip-shap
```

### 5. Generate Final Kaggle Submission

```bash
python resume_inference_iterative.py --config configs/config.yaml --data-dir data/
```

The iterative inference script predicts one test date at a time and feeds predictions back into lag/rolling features for later forecast dates.

---

## Validation Strategy

For a standalone validation explanation, see [VALIDATION_STRATEGY.md](VALIDATION_STRATEGY.md).

The project uses **expanding-window time-series validation**, not random splitting.

Random splits are inappropriate for time-series forecasting because they leak future information into the training set and produce unrealistically strong validation metrics.

This implementation validates on the most recent fold, closest to the Kaggle test window:

```text
Train: 2013-01-29 -> 2017-06-30
Gap:   2017-07-01 -> 2017-07-16
Valid: 2017-07-17 -> 2017-08-15
Test:  2017-08-16 -> 2017-08-31
```

The 16-day gap mirrors the Kaggle forecast horizon and helps reduce leakage from recent lag features.

---

## Feature Engineering

| Category | Features |
|---|---|
| Lag features | Sales lagged by 1, 7, 14, and 28 days |
| Rolling stats | 7/14/28-day mean, median, std, min, max |
| Calendar | Day of week, month, year, quarter, week, weekend, month start/end |
| Cyclical | Sine/cosine encoding for weekly, monthly, and yearly seasonality |
| Holidays | National/local holiday flags, transferred holiday flag, before/after holiday |
| Promotions | Promotion count, promotion rolling rates, promotion streak |
| Oil prices | Oil lag and rolling oil features |
| Transactions | Transaction lag and rolling features with future imputation |
| Store metadata | Store type, cluster, city, state |
| Product hierarchy | Product family encoding |

Important fixes included in the final version:

- Promotion counts are stored as `int16` because Kaggle promotion values exceed the `int8` range.
- Future transaction values are imputed instead of treated as zero.
- Test-time forecasts use iterative prediction so lag features remain meaningful across the 16-day horizon.

---

## Models

### Baselines

| Model | Description |
|---|---|
| Naive | Carries forward the most recent observed value |
| Moving Average | Uses recent rolling sales averages |
| Linear Regression | Lightweight baseline using tabular features |

### Advanced Models

| Model | Role |
|---|---|
| LightGBM | Fast gradient boosting for large tabular data |
| XGBoost | Strong regularized tree ensemble |
| CatBoost | Robust boosting model with strong categorical performance |

All advanced models train on `log1p(sales)` and invert with `expm1` during prediction to align with RMSLE.

### Ensemble

The final prediction blends LightGBM, XGBoost, and CatBoost using weighted averaging. Manual weights are configured in `configs/config.yaml`; the ensemble module also supports validation-based inverse-RMSLE weighting.

---

## Evaluation

Primary metric:

```text
RMSLE - Root Mean Squared Logarithmic Error
```

Additional metrics:

- RMSE
- MAE
- MAPE

Error analysis includes:

- Overall validation metrics
- Per-store RMSLE breakdown
- Per-family RMSLE breakdown
- Holiday vs non-holiday error comparison
- Promotion vs non-promotion error comparison
- Daily residual analysis
- Residual distribution plots

Generated plots are stored in `outputs/plots/`.

---

## Explainability

For a standalone feature-importance and explainability explanation, see [EXPLAINABILITY_ANALYSIS.md](EXPLAINABILITY_ANALYSIS.md).

The project includes SHAP analysis support for tree models:

- Global feature importance
- SHAP summary/bar plots
- Model interpretation artifacts

SHAP can be skipped for faster training:

```bash
python train.py --skip-shap
```

---

## Latest Local Result

The final local Kaggle submission generated during development was:

```text
outputs/submissions/submission_iterative_ensemble_fixed_20260528_202654.csv
```

Validation RMSLE after the final retraining workflow was approximately:

```text
0.3518
```

The final iterative submission had a realistic prediction scale:

```text
Rows: 28512
Min sales: 0.0000
Max sales: 15381.3529
Mean sales: 438.0394
```

---

## Reproducibility

The project is designed to be reproducible:

- Fixed random seed in config
- Config-driven model parameters
- Versioned source code
- Git-ignored generated artifacts
- MLflow-compatible tracking
- Deterministic submission format

---

## Limitations and Future Improvements

For a standalone short report, see [LIMITATIONS_IMPROVEMENT_PLAN.md](LIMITATIONS_IMPROVEMENT_PLAN.md).

Current limitations:

- Future transaction values are imputed because Kaggle test transactions are unavailable.
- Holiday features can be enriched with more detailed local/regional event processing.
- Model training is compute-heavy because three boosted models are trained on millions of rows.

Future improvements:

- Cross-validated target encoding for store-family combinations.
- Multiple LightGBM lag-horizon models inspired by top Kaggle approaches.
- Direct multi-horizon modeling to reduce recursive error accumulation.
- More granular holiday/event feature processing.
- Dockerized runtime for deployment reproducibility.
- DVC or cloud storage integration for data/model artifact versioning.

---

## Assessment Summary

This solution demonstrates:

- End-to-end ML system design.
- Time-series-aware validation.
- Modular, maintainable code organization.
- Model experimentation and ensembling.
- Explainability and error analysis.
- Production-oriented repository hygiene for GitHub submission.
