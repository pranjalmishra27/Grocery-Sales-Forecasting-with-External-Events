# Short Report: Limitations and Improvement Plan

## Project Summary

This project builds an end-to-end forecasting pipeline for the Kaggle Store Sales problem. It uses historical sales, promotions, store metadata, holidays, oil prices, and transaction data to forecast future sales across store and product-family combinations.

The final solution includes:

- Modular ingestion and feature engineering.
- Time-aware validation.
- LightGBM, XGBoost, and CatBoost models.
- Weighted ensemble predictions.
- Iterative test-time inference.
- Error analysis and explainability support.
- GitHub-ready repository structure.

## Current Strengths

| Area | Strength |
|---|---|
| Architecture | Modular pipeline with clear separation of ingestion, features, models, validation, and evaluation |
| Validation | Expanding-window time-series validation with a 16-day gap |
| Modeling | Ensemble of strong tabular gradient boosting models |
| Target handling | `log1p(sales)` transformation aligned with RMSLE |
| Inference | Iterative prediction keeps lag features valid across the test horizon |
| Explainability | Feature importance, SHAP-ready workflow, and error-analysis plots |
| Reproducibility | Config-driven parameters, fixed seed, and Git-ignored generated artifacts |

## Key Limitations

### 1. Future Transactions Are Not Known

The Kaggle test set does not include future transaction counts. Since transactions are a strong demand signal, the project imputes future transactions using historical store and weekday-level patterns.

This is useful, but it introduces uncertainty.

Potential impact:

- Forecasts may be less accurate when real future footfall changes suddenly.
- Holiday or event-driven transaction spikes may not be fully captured.
- Store-level changes in customer traffic may be underestimated.

### 2. Recursive Forecasting Can Accumulate Error

The final submission uses iterative inference. Each predicted day is inserted back into the dataset so later lag and rolling features can be computed.

This is necessary for lag-based models, but it can accumulate error over the 16-day forecast horizon.

Potential impact:

- If early forecast dates are too high or too low, later dates may inherit that bias.
- Rolling features can amplify systematic errors.

### 3. Holiday Features Are Simplified

The current implementation includes national and local holiday indicators, transferred holiday flags, and before/after holiday features.

However, the Kaggle holiday dataset contains richer information, including event type, locale, locale name, and descriptions.

Potential impact:

- Some holidays may have very different demand effects.
- Local and regional holidays may not be fully matched to store geography.
- Special events such as sports or earthquake relief periods may need custom handling.

### 4. Categorical Encoding Is Basic

The project uses label encoding for categories such as family, city, state, store type, and cluster.

Tree models can handle this reasonably well, but label encoding can imply artificial ordering.

Potential impact:

- Some categorical relationships may be harder for the model to learn.
- Store-family patterns may benefit from target encoding or embedding-style features.

### 5. Model Training Is Compute-Heavy

The pipeline trains three boosted tree models on millions of rows.

Potential impact:

- Training can take a long time on a local laptop.
- Hyperparameter tuning is expensive.
- SHAP analysis can be slow if run on large samples.

### 6. External Data Coverage Is Limited

The project uses only the external files provided by Kaggle: oil, holidays, stores, and transactions.

Potential impact:

- Weather, local events, inflation, supply constraints, and competitor behavior are not modeled.
- Sudden demand shocks may be difficult to predict.

### 7. No Automated CI/CD Yet

The project is GitHub-ready, but it does not yet include automated tests, linting, or CI workflows.

Potential impact:

- Future code changes may introduce regressions.
- Reproducibility checks are manual.

## Improvement Plan

## Phase 1: Short-Term Improvements

### 1. Improve Holiday Feature Engineering

Add richer holiday processing:

- Separate national, regional, and local holidays.
- Match local holidays to store city.
- Match regional holidays to store state.
- Remove transferred holidays that did not occur.
- Add selected event-description flags for high-impact events.

Expected benefit:

- Better holiday-period forecasts.
- Lower errors around special event dates.

### 2. Add Store-Family Target Encoding

Create leakage-safe target encoding for:

- store-family average sales
- family average sales
- store average sales
- city-family average sales

Expected benefit:

- Better modeling of structural demand differences.
- Improved predictions for sparse or low-volume product families.

### 3. Add More Lag Horizons

Inspired by strong Kaggle approaches, train variants with different lag windows:

- short horizon: 7-day lag focus
- medium horizon: 56-day lag focus
- yearly seasonality: 365-day lag focus
- long history: 730-day lag focus

Expected benefit:

- Better capture of weekly and yearly patterns.
- More diverse ensemble predictions.

### 4. Tune Ensemble Weights

Use recent validation folds to optimize ensemble weights instead of relying only on manual weights.

Expected benefit:

- Better blending of model strengths.
- Lower validation RMSLE.

## Phase 2: Medium-Term Improvements

### 5. Add Direct Multi-Horizon Models

Train models that predict the full 16-day horizon more directly instead of relying only on recursive prediction.

Possible approaches:

- one model per forecast day
- multi-output regression
- Darts/LightGBM-style horizon modeling

Expected benefit:

- Reduced recursive error accumulation.
- Better horizon-specific calibration.

### 6. Improve Transaction Forecasting

Instead of simple imputation, build a separate transaction forecasting model.

Inputs could include:

- store
- weekday
- holidays
- promotions
- recent transaction lags
- oil and calendar features

Expected benefit:

- More realistic transaction covariates during test inference.
- Better sales predictions for high-traffic stores.

### 7. Add Automated Tests

Add unit tests for:

- data loading
- feature generation
- validation split correctness
- submission format
- no negative predictions
- no future leakage in lag features

Expected benefit:

- Safer future modifications.
- Stronger engineering quality for assessment and production readiness.

## Phase 3: Long-Term Improvements

### 8. Add CI/CD

Add GitHub Actions for:

- dependency installation
- linting
- unit tests
- basic pipeline smoke test

Expected benefit:

- More professional deployment workflow.
- Faster detection of broken changes.

### 9. Add Docker Support

Create a Dockerfile and optional docker-compose setup.

Expected benefit:

- Reproducible runtime environment.
- Easier deployment and handoff.

### 10. Add Data and Model Versioning

Use DVC or cloud artifact storage for:

- raw datasets
- processed feature snapshots
- trained models
- submissions
- validation reports

Expected benefit:

- Better experiment reproducibility.
- Cleaner collaboration workflow.

### 11. Explore Deep Time-Series Models

Evaluate models such as:

- Temporal Fusion Transformer
- N-BEATS
- DeepAR
- Darts global forecasting models

Expected benefit:

- Better sequence modeling.
- Potential improvements for complex seasonality and cross-series learning.

## Risk Mitigation Plan

| Risk | Mitigation |
|---|---|
| Leakage from time features | Use expanding-window validation and shifted lag/rolling features |
| Overfitting boosted models | Early stopping, validation monitoring, regularization |
| Incorrect submission scale | Validate prediction min, max, mean, and row count |
| Future transaction uncertainty | Impute transactions and plan a transaction forecasting model |
| Recursive error accumulation | Use iterative inference now; explore direct multi-horizon models later |
| Large generated artifacts in Git | `.gitignore` excludes data, models, logs, MLflow runs, and submissions |

## Recommended Next Steps

1. Submit the current GitHub-ready project.
2. Upload the final iterative Kaggle submission CSV separately.
3. Add richer holiday feature engineering.
4. Add leakage-safe target encoding.
5. Add tests for validation splits and feature generation.
6. Add GitHub Actions for automated checks.

## Conclusion

The current solution is strong enough for the assessment because it demonstrates a complete, modular, and time-aware forecasting system. The main limitations are known and documented, and the improvement plan provides a realistic roadmap from local assessment project to production-grade forecasting platform.
