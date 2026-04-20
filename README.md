# Bitcoin-FX Predictability: Regime-Dependent Information Transmission

> **MSc Dissertation** — Bayes Business School, City University of London  
> **In collaboration with the Bank of England**  
> **Author**: Rajnish Panwar | MSc Business Analytics

---

## Overview

We investigate whether exchange rate movements in major, emerging-market, and commodity-linked currencies contain predictive information for Bitcoin returns — and critically, *whether this predictability is regime-dependent*.

Using daily data spanning 2017–2025 across 24 assets, we test three formal hypotheses:

| Hypothesis | Description |
|-----------|-------------|
| **H1** | FX returns have no linear Granger-causal relationship with Bitcoin returns (weak-form efficiency) |
| **H2** | FX-Bitcoin predictability is regime-dependent, stronger during EM currency stress episodes |
| **H3** | On-chain metrics contain orthogonal predictive information to FX signals |

---

## Novel Contributions

1. **EM Capital Flight Index** — novel composite stress indicator from 6 emerging-market FX pairs
2. **Post-ETF structural break analysis** — formal Chow test at Bitcoin ETF approval date (January 2024)
3. **TFT attention visualization** — which FX pairs the model attends to per regime
4. **Regime-conditional evaluation** — all models benchmarked separately in calm vs. stress regimes

---

## Results (Selected)

| Model | Task | Metric | Value |
|-------|------|--------|-------|
| Random Forest | Return prediction | RMSE | **0.0249** |
| XGBoost | Volatility prediction | RMSE | **0.1055** |
| DM test (HLN-corrected) | Statistical significance | — | Applied |
| Model Confidence Set | Hansen et al. (2011) | — | Applied |
| Block bootstrap CIs | Confidence intervals | 95% | Applied |

---

## Models Deployed

| Paradigm | Models |
|----------|--------|
| Econometric | ARIMA, VAR, GARCH, ARIMAX, Ridge/Lasso/ElasticNet, MS-VAR |
| Machine Learning | Random Forest, XGBoost, LightGBM, CatBoost, Stacking ensemble |
| Deep Learning | LSTM, GRU, PatchTST, Temporal Fusion Transformer, N-HiTS |
| Statistical Evaluation | Diebold-Mariano (HLN-corrected), Model Confidence Set, Granger causality, Chow test |

---

## Quickstart

```bash
# 1. Create environment
make setup
conda activate btc_fx_research

# 2. Run full pipeline
make all

# 3. Launch interactive dashboard
make dashboard
```

---

## Project Structure

```
btc_fx_research/
├── config/
│   ├── settings.yaml   # All parameters — no magic numbers in code
│   └── assets.yaml     # All data assets: tickers, sources, categories
├── src/
│   ├── data/           # Collection + cleaning
│   ├── features/       # 9 feature groups, 5 feature sets
│   ├── models/         # Econometric, ML, DL model implementations
│   ├── evaluation/     # DM test, MCS, bootstrap CIs, all from scratch
│   └── visualization/  # Regime plots, SHAP, attention maps
├── notebooks/          # Step-by-step analysis (import from src/)
│   ├── 01_data_audit.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_features.ipynb
│   ├── 04_econometric.ipynb
│   ├── 05_ml.ipynb
│   ├── 06_dl.ipynb
│   └── 07_evaluation.ipynb
├── app/                # Streamlit interactive dashboard
├── tests/              # 91 unit tests
├── results/            # figures/, tables/, models/
├── paper/              # Research paper (LaTeX)
├── environment.yml
└── Makefile
```

---

## Feature Engineering

9 feature groups built across 5 feature sets:

- BTC return lags and rolling statistics
- FX return lags (major, emerging, commodity-linked)
- Cross-asset correlations (rolling DCC-GARCH)
- EM Capital Flight Index (novel — composite of 6 EM FX pairs)
- Macro controls (VIX, DXY, Gold, S&P 500, US 10Y yield)
- On-chain metrics (hash rate, active addresses, SOPR, NVT ratio, exchange flows)
- Sentiment (Crypto Fear & Greed Index, Google Trends)
- Regime indicators (Markov-switching states, VIX regimes)
- Calendar effects (day-of-week, month-end, ETF post-period dummy)

---

## Evaluation Framework

- **Walk-forward validation**: 3-year initial window, monthly refit, never looks ahead
- **Diebold-Mariano test** (Harvey-Leybourne-Newbold corrected) for pairwise model comparison
- **Model Confidence Set** (Hansen et al., 2011) — statistically superior model set
- **Block bootstrap** confidence intervals (1,000 samples, 95% CI)
- **Chow test** at ETF approval date (structural break identification)
- **Granger causality** — FX → BTC predictability testing

---

## Tech Stack

| Layer | Tools |
|-------|-------|
| Data | `yfinance` · FRED API · CoinMetrics · `pytrends` |
| Econometric | `statsmodels` · `arch` (GARCH) |
| ML | `scikit-learn` · `XGBoost` · `LightGBM` · `CatBoost` · `SHAP` · `Optuna` |
| Deep Learning | `PyTorch` · `pytorch-forecasting` (TFT, N-HiTS) |
| Evaluation | Custom DM test · MCS · bootstrap CIs |
| Tracking | `MLflow` |
| Dashboard | `Streamlit` · `Plotly` |
| Testing | `pytest` — 91 unit tests |

---

## License

Academic research — Bayes Business School / City, University of London.
