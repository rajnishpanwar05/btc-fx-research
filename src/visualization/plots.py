"""
plots.py — Centralized plotting functions
==========================================
All figures generated through this module to ensure:
  - Consistent style (from config/settings.yaml)
  - 300 DPI publication quality
  - Automatic saving to results/figures/
  - No duplicated plot code across notebooks

Functions (to be implemented per step):
  - plot_price_series()         — Step 2
  - plot_correlation_heatmap()  — Step 3
  - plot_rolling_correlation()  — Step 3
  - plot_regime_overlay()       — Step 3
  - plot_network_graph()        — Step 3
  - plot_feature_importance()   — Step 4
  - plot_factor_loadings()      — Step 4
  - plot_garch_volatility()     — Step 5
  - plot_dcc_correlations()     — Step 5
  - plot_markov_regimes()       — Step 5
  - plot_shap_summary()         — Step 6
  - plot_tft_attention()        — Step 7
  - plot_forecast_comparison()  — Step 8
  - plot_dm_test_results()      — Step 8
  - plot_trading_pnl()          — Step 9
"""

# Implementation across Steps 2-9
