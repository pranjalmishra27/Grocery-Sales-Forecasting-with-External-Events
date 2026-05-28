# Feature Importance and Explainability Analysis

This document explains how feature importance and model explainability are handled in the grocery sales forecasting project.

## Purpose

Forecasting models can produce strong predictions without being easy to interpret. For an AI Solution Architect assessment, it is important to show not only model performance, but also how the system can explain:

- Which features influence predictions.
- Which stores or product families are harder to forecast.
- Whether model errors are concentrated around holidays, promotions, or specific time periods.
- How the solution can be monitored and improved after deployment.

The project supports explainability through:

1. Model feature importance.
2. SHAP analysis for tree-based models.
3. Error analysis by store, family, date, holiday, and promotion flag.
4. Validation metrics tracked through MLflow-compatible logging.

## Explainability Workflow

```mermaid
flowchart TD
    A[Trained LightGBM / XGBoost / CatBoost Models] --> B[Validation Predictions]
    B --> C[Overall Metrics]
    B --> D[Store-Level Error Analysis]
    B --> E[Family-Level Error Analysis]
    B --> F[Holiday and Promotion Error Analysis]
    A --> G[Feature Importance]
    A --> H[SHAP Analysis]
    C --> I[MLflow Metrics]
    D --> J[Plots]
    E --> J
    F --> J
    G --> J
    H --> J
```

## Feature Importance

Tree-based models such as LightGBM, XGBoost, and CatBoost provide built-in feature importance signals.

In this project:

- LightGBM stores gain-based feature importance after training.
- XGBoost stores feature importance from the trained booster.
- CatBoost stores feature importance from the trained CatBoost model.

Feature importance helps identify which engineered signals are most useful, such as:

- recent sales lags
- rolling sales means
- promotion counts
- day-of-week effects
- product family
- store metadata
- transactions
- oil-related features

## SHAP Explainability

SHAP can be used to explain tree-model predictions by estimating each feature's contribution to the model output.

The SHAP workflow is implemented in:

```text
src/explainability/shap_analysis.py
```

The training script can run SHAP analysis after model training:

```bash
python train.py --config configs/config.yaml --data-dir data/
```

For faster experimentation, SHAP can be skipped:

```bash
python train.py --config configs/config.yaml --data-dir data/ --skip-shap
```

## Why SHAP Is Useful

SHAP helps answer questions such as:

| Question | Example Use |
|---|---|
| Which features drive high sales forecasts? | Check whether promotions, lags, and rolling demand are behaving correctly |
| Which features reduce predictions? | Identify low-demand stores, product families, or seasonal periods |
| Are holiday features meaningful? | Confirm holiday/event features influence forecasts where expected |
| Are transaction features dominating too much? | Monitor risk from imputed future transactions |
| Are model decisions explainable to stakeholders? | Support business review and assessment discussion |

## Error Analysis

Explainability is not only about feature importance. It also includes understanding where the model fails.

The project includes error analysis in:

```text
src/evaluation/error_analysis.py
```

This module analyzes validation predictions and generates:

- overall validation metrics
- store-level RMSLE breakdown
- family-level RMSLE breakdown
- holiday vs non-holiday error comparison
- promotion vs non-promotion error comparison
- daily error trends
- residual distribution plots

Generated plots are stored under:

```text
outputs/plots/
```

## Generated Explainability Artifacts

The project can produce the following plot artifacts:

| Artifact | Purpose |
|---|---|
| `store_rmsle.png` | Identifies stores with the highest validation error |
| `family_rmsle.png` | Identifies product families with the highest validation error |
| `holiday_promo_errors.png` | Compares model error across holidays and promotions |
| `residuals.png` | Shows residual distribution and daily error patterns |
| `shap_importance.csv` | Stores SHAP-based feature importance values when SHAP is enabled |

## Interpreting Important Feature Groups

### Lag Features

Lag features capture recent historical demand. They are usually among the strongest predictors in retail forecasting.

Examples:

```text
lag_1d
lag_7d
lag_14d
lag_28d
```

These features help the model learn short-term demand continuity and weekly seasonality.

### Rolling Features

Rolling statistics smooth recent sales behavior and help reduce noise.

Examples:

```text
rolling_mean_7d
rolling_median_14d
rolling_std_28d
rolling_max_28d
```

They are useful for identifying stable demand, volatility, and recent spikes.

### Promotion Features

Promotions can create sudden demand increases.

Examples:

```text
onpromotion
promo_rolling_7d
promo_streak
```

The final project keeps promotion counts as `int16` because Kaggle promotion values exceed the `int8` range.

### Calendar Features

Calendar features capture weekly, monthly, and yearly seasonality.

Examples:

```text
dayofweek
month
is_weekend
sin_dayofweek
cos_dayofweek
sin_dayofyear
cos_dayofyear
```

These features are important because grocery demand often changes by weekday, month, and season.

### Holiday Features

Holiday flags help the model account for demand shifts around national and local events.

Examples:

```text
is_holiday
is_national_holiday
is_local_holiday
holiday_before
holiday_after
```

Error analysis checks whether validation errors are worse around holidays.

### Transaction Features

Transaction counts are strong demand indicators. However, test-period transactions are unavailable in the Kaggle dataset.

The project imputes future transaction values using historical store and weekday-level patterns.

This is useful but should be monitored, because transaction imputation can introduce uncertainty.

### Store and Family Features

Store metadata and product family features help the model learn structural differences across locations and product categories.

Examples:

```text
store_nbr
family
type
cluster
city
state
```

These features help explain why some stores or families consistently have higher or lower sales.

## Model Monitoring Perspective

In a production setting, the same explainability approach can support monitoring:

- Track RMSLE or MAE by store and family.
- Monitor drift in promotion counts and transaction patterns.
- Compare holiday-period errors against normal-day errors.
- Review top SHAP features after retraining.
- Alert when prediction distributions shift significantly from historical sales.

## Assessment Talking Points

For the assessment, the explainability layer demonstrates:

- The model is not treated as a black box.
- Forecast errors are analyzed by operational dimensions.
- Feature importance can be used to validate business intuition.
- SHAP can support stakeholder explanations.
- Monitoring can be built from the same metrics and artifacts.

## Summary

The project uses feature importance, SHAP-ready analysis, and detailed validation error breakdowns to explain model behavior.

This makes the forecasting system easier to trust, debug, and improve after deployment.
