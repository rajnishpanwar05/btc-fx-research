"""
ml.py — Machine learning model suite
=======================================
Models implemented:
  - Random Forest (with Optuna hyperparameter tuning)
  - XGBoost (with Optuna + early stopping)
  - LightGBM (with Optuna + early stopping)
  - CatBoost
  - Stacking ensemble (meta-learner on top 3 models)

All models:
  - Walk-forward cross-validation (no lookahead bias)
  - SHAP explainability
  - Feature importance (permutation + SHAP)
  - Conformal prediction intervals

Run:
    python -m src.models.ml
    make models-ml
"""

# Implementation in Step 6
