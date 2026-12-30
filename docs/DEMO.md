# End-to-End Demo: What You’ll Get

This short demo shows exactly what you (or a reviewer) will see when running the project: fresh tuning results, two example player projections, and explainability visuals — all saved as images you can open and share.

## Prerequisites
- Create a virtualenv and install dependencies:
```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## 1) Tune Models and Persist the Best Pipeline
Run the unified tuner. It uses the same features and preprocessor as production, evaluates several models, prints a comparison table, and saves the best pipeline to `models/best_pipeline.pkl`.
```
PYTHONPATH=src MPLBACKEND=Agg python src/model_tuning_and_comparison.py
```
Example output (your numbers may vary):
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

[tuning] Saved tuned best pipeline to: models/best_pipeline.pkl
```

## 2) Generate Player Projections (Saved PNGs)
Project future market values for named players and save the resulting plots.
```
python src/cli.py "Jamal Musiala" --years 5 --freq YE --save outputs/musiala.png --no-show
python src/cli.py "Marco Reus"   --years 3 --freq YE --save outputs/reus.png    --no-show
```
What you’ll get:

- Jamal Musiala projection (saved):

  ![Projection: Jamal Musiala](../outputs/musiala.png)

- Marco Reus projection (saved):

  ![Projection: Marco Reus](../outputs/reus.png)

Notes:
- Both players were in the training data, so the first point sits close to their known price. With Musiala held out, the model estimates about €83M instead of his listed €110M.
- Use `YE` (year-end). `Y` is deprecated in recent pandas.
- `--no-show` avoids opening a GUI window (handy for servers/CI),
- `--save` sets the output path.

## 3) Explainability (Global Importance + SHAP)
Create explainability graphics for the currently saved best pipeline.
```
PYTHONPATH=src MPLBACKEND=Agg python src/explainability.py \
  --save outputs/feature_importance.png \
  --shap --save-shap outputs/shap_summary.png
```
What you’ll get:

- Global feature importance (bar chart):

  ![Feature Importance](../outputs/feature_importance.png)

- SHAP summary plot (top features and direction of effect):

  ![SHAP Summary](../outputs/shap_summary.png)

## 4) Optional: Interactive CLI
You can also run interactively and enter prompts on demand:
```
python src/cli.py --interactive
# or
python src/final.py  # defaults to interactive
```

## Recap: Artifacts Produced
- Tuned best pipeline: `models/best_pipeline.pkl` (used by the CLI)
- Projections saved: `outputs/musiala.png`, `outputs/reus.png`
- Explainability saved: `outputs/feature_importance.png`, `outputs/shap_summary.png`

Open these PNGs to see exactly what a user would get from running the project end‑to‑end.
