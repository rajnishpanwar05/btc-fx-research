"""
build.py — Feature engineering pipeline
=========================================
Builds the full feature set from cleaned data:
  - Return lags (1, 2, 3, 5, 10, 21 days)
  - Rolling statistics (mean, std, skew, kurtosis)
  - Currency momentum factors (1m, 3m, 12m)
  - PCA-based FX factors (Dollar, EM Risk, Commodity)
  - Carry trade differentials
  - On-chain metrics (hash rate, exchange flows, SOPR)
  - Sentiment features (Fear & Greed, Google Trends)
  - Regime indicators (VIX-based, MS-VAR states)

Run:
    python -m src.features.build
    make features
"""

# Implementation in Step 4
