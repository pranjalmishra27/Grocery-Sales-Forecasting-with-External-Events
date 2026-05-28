# Validation Strategy Explanation

This document explains the validation design used for the grocery sales forecasting project.

## Why Validation Strategy Matters

The target is a time-series forecasting problem. The model predicts future sales using historical sales, promotions, store metadata, holidays, oil prices, and transactions.

Because the observations are ordered by time, a random train/test split would leak future information into the training set. That would make validation performance look better than it really is and would not reflect the Kaggle test scenario.

The solution therefore uses a time-aware validation strategy.

## Chosen Strategy

The project uses an **expanding-window validation split** with a forecast gap.

```text
Historical data grows over time.
Validation always happens after the training period.
The validation window is never mixed into training.
```

This mirrors how the model is used in production:

1. Train on historical data.
2. Forecast a future period.
3. Compare forecasts against actual future sales once they become available.

## Final Validation Fold

The final model selection uses the validation fold closest to the Kaggle test period:

```text
Train: 2013-01-29 -> 2017-06-30
Gap:   2017-07-01 -> 2017-07-16
Valid: 2017-07-17 -> 2017-08-15
Test:  2017-08-16 -> 2017-08-31
```

The Kaggle test set covers:

```text
2017-08-16 -> 2017-08-31
```

Using the most recent validation fold makes the validation distribution more similar to the hidden Kaggle test distribution.

## Why Use a Gap?

The feature set includes lag and rolling features, such as:

- sales lagged by 1, 7, 14, and 28 days
- 7/14/28-day rolling means
- rolling medians, standard deviations, minimums, and maximums

Without a gap, recent training rows may sit immediately next to validation rows. That can make validation easier than the real test scenario.

The project uses a `16` day gap because the Kaggle forecast horizon is 16 days.

```text
Training data ends
        |
        | 16-day gap
        v
Validation forecast period begins
```

This gives a more realistic estimate of how the model performs when forecasting the future test window.

## Expanding-Window Design

The validation module can create multiple folds. Each fold trains on all available history up to a cutoff date and validates on a later window.

Example pattern:

```text
Fold 1:
Train: [oldest data ---------------------- cutoff]
Gap:                                  [gap]
Valid:                                     [future window]

Fold 2:
Train: [oldest data --------------- cutoff]
Gap:                             [gap]
Valid:                                [future window]
```

In the final workflow, the most recent fold is used for reporting because it is closest to the hidden test period.

## Why Not Random Split?

Random splitting is avoided because it can cause:

- Future sales patterns appearing in training.
- Validation rows from the same store/family appearing before and after training rows.
- Overly optimistic metrics.
- Poor correlation between validation score and Kaggle score.

For example, if August 2017 rows are randomly mixed into training, the model may learn patterns that should only be available after the forecast date.

## Why Not Simple Holdout Without Gap?

A simple holdout split is better than random splitting, but still not ideal when lag/rolling features are heavily used.

Without a gap, validation rows can be too close to the training rows. The model may benefit from very recent lag features in a way that is less representative of multi-step test forecasting.

The gap-aware split better reflects the operational forecasting problem.

## Metrics

The primary metric is:

```text
RMSLE - Root Mean Squared Logarithmic Error
```

This is the Kaggle competition metric.

The project also reports:

| Metric | Purpose |
|---|---|
| RMSLE | Primary competition metric; penalizes relative error |
| RMSE | Measures absolute error with strong penalty for large misses |
| MAE | Easier-to-interpret average absolute error |
| MAPE | Percentage-style error view |

## Target Transformation

The boosted tree models train on:

```text
log1p(sales)
```

Predictions are transformed back using:

```text
expm1(prediction)
```

This aligns training with RMSLE and helps stabilize high-volume product families.

## Validation vs Final Training

The workflow has two phases:

### 1. Validation Phase

Models are trained on the validation training window and evaluated on the validation window.

This phase estimates model quality and produces error-analysis artifacts.

### 2. Final Submission Phase

After validation, final models are retrained on the full available training history.

This is done because, for the actual Kaggle submission, all historical training data is available and should be used.

```text
Validation phase:
Train subset -> validate on future holdout

Final phase:
Train full history -> predict Kaggle test period
```

## Test-Time Iterative Inference

The Kaggle test horizon is 16 days. Since many features depend on previous sales, a one-shot prediction would leave future lag features incomplete.

The final inference therefore uses an iterative approach:

```text
Predict 2017-08-16
Insert predictions into history
Rebuild lag/rolling features

Predict 2017-08-17
Insert predictions into history
Rebuild lag/rolling features

Continue until 2017-08-31
```

This keeps lag and rolling features meaningful throughout the forecast horizon.

## Final Validation Result

The final validation workflow produced an ensemble RMSLE of approximately:

```text
0.3518
```

This score is based on the recent time-aware validation fold and is a more reliable indicator than a random split score.

## Summary

The validation strategy is designed to be:

- Time-aware.
- Leakage-resistant.
- Similar to the Kaggle hidden test setup.
- Compatible with lag and rolling features.
- Useful for both model selection and assessment explanation.

This is why the project uses expanding-window validation with a 16-day gap and iterative inference for final submission generation.
