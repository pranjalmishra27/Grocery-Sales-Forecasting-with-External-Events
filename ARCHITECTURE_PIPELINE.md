# Architecture and Pipeline Diagram

This document summarizes the end-to-end architecture for the grocery sales forecasting solution.

## High-Level Architecture

```mermaid
flowchart TD
    A[Raw Kaggle CSV Files] --> B[Ingestion Layer]
    B --> C[Feature Engineering Layer]
    C --> D[Time-Series Validation]
    D --> E1[LightGBM Model]
    D --> E2[XGBoost Model]
    D --> E3[CatBoost Model]
    E1 --> F[Weighted Ensemble]
    E2 --> F
    E3 --> F
    F --> G[Validation Metrics and Error Analysis]
    F --> H[Iterative Test Inference]
    H --> I[Kaggle Submission CSV]
    G --> J[Plots and Explainability Artifacts]
    D --> K[MLflow Tracking]
    E1 --> K
    E2 --> K
    E3 --> K
    F --> K
```

## Detailed Pipeline

```mermaid
flowchart LR
    subgraph Data["Data Sources"]
        D1[train.csv]
        D2[test.csv]
        D3[stores.csv]
        D4[oil.csv]
        D5[holidays_events.csv]
        D6[transactions.csv]
    end

    subgraph Ingestion["Ingestion"]
        I1[Load CSV files]
        I2[Validate schema]
        I3[Cast data types]
        I4[Merge external data]
    end

    subgraph Features["Feature Engineering"]
        F1[Calendar features]
        F2[Lag features]
        F3[Rolling sales stats]
        F4[Promotion features]
        F5[Oil features]
        F6[Transaction features]
        F7[Store and family encodings]
    end

    subgraph Validation["Validation"]
        V1[Expanding-window split]
        V2[16-day forecast gap]
        V3[Recent validation fold]
    end

    subgraph Models["Model Training"]
        M1[LightGBM]
        M2[XGBoost]
        M3[CatBoost]
    end

    subgraph Output["Outputs"]
        O1[Weighted ensemble]
        O2[Error analysis plots]
        O3[Saved model artifacts]
        O4[Iterative submission]
    end

    Data --> Ingestion --> Features --> Validation --> Models --> O1
    O1 --> O2
    O1 --> O3
    O1 --> O4
```

## Runtime Flow

```text
1. Load raw data from data/
2. Merge train/test with stores, oil, holidays, and transactions
3. Build feature matrix:
   - calendar and cyclical features
   - lag and rolling sales features
   - promotion features
   - oil and transaction features
   - categorical encodings
4. Create expanding-window validation split
5. Train LightGBM, XGBoost, and CatBoost on log1p(sales)
6. Blend model predictions with a weighted ensemble
7. Evaluate RMSLE, RMSE, MAE, and MAPE
8. Retrain final models on full available history
9. Run iterative inference for the 16-day Kaggle test horizon
10. Save final submission CSV
```

## Key Design Decisions

| Area | Decision | Reason |
|---|---|---|
| Validation | Expanding-window split | Prevents future leakage in time-series data |
| Forecast horizon | 16-day gap and iterative inference | Matches Kaggle test horizon and keeps lag features valid |
| Target | `log1p(sales)` | Aligns model training with RMSLE |
| Models | LightGBM, XGBoost, CatBoost | Strong tabular ensemble with complementary behavior |
| Transactions | Future imputation | Test-period transactions are unavailable |
| Promotions | `int16` type | Promotion counts exceed the `int8` range |
| Outputs | Generated artifacts ignored by Git | Keeps repository clean and reproducible |

## Artifact Flow

```mermaid
flowchart TD
    A[train.py] --> B[outputs/models]
    A --> C[outputs/plots]
    A --> D[mlflow_artifacts]
    B --> E[resume_inference_iterative.py]
    E --> F[outputs/submissions]

    G[configs/config.yaml] --> A
    G --> E
    H[data CSV files] --> A
    H --> E
```

## Final Submission Path

The supported Kaggle submission path is:

```bash
python resume_inference_iterative.py --config configs/config.yaml --data-dir data/
```

This script predicts each test date sequentially, inserts the predicted sales back into the working dataframe, rebuilds lag/rolling features, and then predicts the next date.
