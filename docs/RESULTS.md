# Results

This page summarizes model selection results and provides instructions to reproduce metrics and plots.

## Reproduce

Run the tuning script, which performs GridSearchCV over several estimators with a shared preprocessing pipeline and evaluates on a held-out test set.

```
python src/model_tuning_and_comparison.py
```

You will see, for each model:
- Best hyperparameters (from cross-validation)
- Test RMSE and R²

At the end, a sorted comparison table is printed and two bar plots (RMSE, R²) are displayed.

## Headline Metrics (latest run)

Prices are in millions of euros. Exact numbers depend on library versions; these use the versions in `requirements.txt`.

- Best model: XGBoost
- Test RMSE: 4.65
- Test MAE:  2.59
- Test R²:   0.886
- Test samples (n): 102
- Best params: `{'model__learning_rate': 0.1, 'model__n_estimators': 200, 'model__subsample': 0.7}`

One split of 102 players is small, so I also ran 5-fold cross-validation over all 510 players with five different shuffles. The average was R² 0.856 (0.818 to 0.874), RMSE 5.54 and MAE 2.71. That is the fairer number to quote. For comparison, guessing that every player is worth their peak price scores R² 0.479.

## Correction: Earlier Scores Were Too High

An earlier version of this page reported R² 1.000, and the demo page reported 0.973. Both came from target leakage:

- **1.000:** the split files dropped `price` but kept `price_eur`, an identical copy of the target.
- **0.973:** the model used `price_to_max`, which is the current price divided by the peak price. Together with `max_price_eur`, that gives away the exact answer.

Both inputs are gone, and the model has been retrained.

## What the Score Means

- The model estimates current value mostly from **peak value and age**. Peak value equals current value for about 40% of players, so this is not a valuation from scratch.
- Predictions for players in the training data are much closer than for new ones (MAE 0.29 against 2.59), so a projection that starts near a known player's price is not evidence of accuracy.

## Example Console Snippet

```
→ Tuning Ridge…
  • Best params: {'model__alpha': 10}
  • Test RMSE = 6.124, R² = 0.802

→ Tuning Lasso…
  • Best params: {'model__alpha': 0.1}
  • Test RMSE = 5.939, R² = 0.814

→ Tuning RandomForest…
  • Best params: {'model__max_depth': 5, 'model__n_estimators': 100}
  • Test RMSE = 5.264, R² = 0.854

→ Tuning XGBoost…
  • Best params: {'model__learning_rate': 0.1, 'model__n_estimators': 200, 'model__subsample': 0.7}
  • Test RMSE = 4.648, R² = 0.886

=== All models compared ===
          model      rmse        r2
0       XGBoost  4.647865  0.885899
1  RandomForest  5.263616  0.853665
2         Lasso  5.939121  0.813695
3         Ridge  6.124015  0.801914
```

## Plots

The tuning script displays two bar plots:
- Test RMSE by model
- Test R² by model

### Explainability
- Global feature importance (bar chart) and optional SHAP summary can be generated with:
  - `python src/explainability.py --save outputs/feature_importance.png`
  - `python src/explainability.py --shap --save-shap outputs/shap_summary.png`
  These plots describe the trained pipeline saved at `models/best_pipeline.pkl`.
