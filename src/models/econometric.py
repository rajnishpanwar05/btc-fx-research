"""
econometric.py — Econometric model suite
==========================================
Models implemented:
  - Naive (persistence) baseline
  - ARIMA / AutoARIMA
  - GARCH(1,1) — volatility modelling
  - DCC-GARCH — dynamic conditional correlations
  - VAR — vector autoregression
  - ARIMAX — ARIMA with exogenous FX regressors
  - MS-VAR — Markov-switching VAR (regime detection)
  - TVP-VAR — time-varying parameter VAR
  - Ridge / Lasso / ElasticNet regression

All models use walk-forward validation from config/settings.yaml.

Run:
    python -m src.models.econometric
    make models-econometric
"""

# Implementation in Step 5
