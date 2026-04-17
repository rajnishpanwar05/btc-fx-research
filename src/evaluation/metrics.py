"""
metrics.py — Statistical evaluation suite
===========================================
Implements the full evaluation framework:

Point metrics:
  - RMSE, MAE, MAPE
  - Directional Accuracy
  - Information Coefficient (IC)

Statistical tests:
  - Diebold-Mariano test (forecast comparison)
  - Giacomini-White test (conditional forecast comparison)
  - Model Confidence Set (Hansen et al.)
  - Bootstrap confidence intervals (1000 samples)
  - Multiple testing correction (Bonferroni / BH)

Causality tests:
  - Granger causality (all 14 FX pairs vs BTC)
  - Johansen cointegration test
  - Structural break detection (Chow test at ETF date)

Economic significance:
  - Simulated trading strategy P&L
  - Sharpe ratio, max drawdown, Calmar ratio
  - Information ratio vs. benchmark

Run:
    python -m src.evaluation.metrics
    make evaluate
"""

# Implementation in Step 8
