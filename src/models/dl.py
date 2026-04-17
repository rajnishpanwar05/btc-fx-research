"""
dl.py — Deep learning model suite
====================================
Models implemented:
  - LSTM baseline (2-layer)
  - GRU baseline (2-layer)
  - Temporal Fusion Transformer (TFT) — state-of-the-art
  - N-HiTS — neural basis expansion for time series
  - Deep ensemble (TFT + N-HiTS + best ML model)

TFT features:
  - Multi-head attention with interpretable weights
  - Variable selection networks per asset category
  - Quantile forecasts (uncertainty quantification)
  - Attention visualization per regime

All models use MLflow for experiment tracking.

Run:
    python -m src.models.dl
    make models-dl
"""

# Implementation in Step 7
