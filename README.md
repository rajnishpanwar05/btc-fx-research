# Bitcoin-FX Predictability: Regime-Dependent Information Transmission

> **Research Brief** | Bayes Business School — MSc Business Analytics  
> **Author**: Rajnish Panwar  
> **Status**: In Progress

---

## Abstract

We investigate whether exchange rate movements in major, emerging-market, and commodity-linked currencies contain predictive information for Bitcoin returns — and critically, *whether this predictability is regime-dependent*. Using daily data spanning 2017–2025 across 24 assets, we test three formal hypotheses: (1) the absence of Granger-causal relationships between FX returns and Bitcoin, (2) regime-conditional predictability driven by EM currency stress and capital-flight dynamics, and (3) the orthogonal information content of on-chain Bitcoin metrics relative to FX signals. We deploy 20+ models across four paradigms — econometric (DCC-GARCH, MS-VAR, TVP-VAR), machine learning (XGBoost, LightGBM, Random Forest), deep learning (Temporal Fusion Transformer, N-HiTS), and ensemble methods — evaluated under a rigorous walk-forward framework with statistical significance testing (Diebold-Mariano, Model Confidence Set, bootstrap confidence intervals). Our findings identify a structural break at the Bitcoin ETF approval date (January 2024) and quantify an EM capital-flight channel that activates during periods of emerging-market currency stress.

---

## Research Questions

| Hypothesis | Description |
|-----------|-------------|
| **H1** | FX returns have no linear Granger-causal relationship with Bitcoin returns (weak-form efficiency) |
| **H2** | FX-Bitcoin predictability is regime-dependent, stronger during EM currency stress episodes |
| **H3** | On-chain metrics contain orthogonal predictive information to FX signals |

---

## Novel Contributions

1. **Post-ETF structural break analysis** — formal Chow test at January 2024 ETF approval
2. **EM Capital Flight Index** — composite stress indicator from 6 emerging-market FX pairs
3. **TFT attention visualization** — shows which FX pairs the model attends to per regime
4. **Regime-conditional evaluation** — all models benchmarked separately in calm vs. stress regimes

---

## Quickstart

```bash
# 1. Create environment
make setup
conda activate btc_fx_research

# 2. Run full pipeline
make all

# 3. Launch dashboard
make dashboard
```

---

## Project Structure

```
btc_fx_research/
├── config/          # settings.yaml, assets.yaml — all parameters here
├── data/            # raw → interim → processed
├── src/             # reusable Python modules
├── notebooks/       # analysis notebooks (import from src/)
├── results/         # figures, tables, saved models
├── paper/           # final research paper
├── app/             # Streamlit interactive dashboard
└── tests/           # unit tests
```

---

## Pipeline

```
Data Collection → EDA → Feature Engineering → Econometric Models
→ ML Models → Deep Learning → Statistical Evaluation → Policy Analysis
→ Paper + Dashboard
```

---

## Tech Stack

| Layer | Tools |
|-------|-------|
| Data | yfinance, FRED API, CoinMetrics, pytrends |
| Econometric | statsmodels, arch (GARCH), pymc (TVP-VAR) |
| ML | scikit-learn, XGBoost, LightGBM, CatBoost, SHAP, Optuna |
| Deep Learning | PyTorch, pytorch-forecasting (TFT), neuralforecast (N-HiTS) |
| Evaluation | DM test, Model Confidence Set, bootstrap CIs |
| Tracking | MLflow |
| Dashboard | Streamlit + Plotly |

---

## Results

*Results will be populated as pipeline runs. See `results/tables/` for model comparisons and `results/figures/` for visualizations.*

---

## License

Academic research use only.
