# SYSTEM STATE — BTC-FX Research Project

> This file is the single source of truth for project progress.
> Read this first if context is lost. Update after every step is completed.

---

## Project Identity

| Field | Value |
|-------|-------|
| **Project Name** | Bitcoin-FX Predictability: Regime-Dependent Information Transmission |
| **Owner** | Rajnish Panwar |
| **Target Role** | ML Engineer / Data Scientist |
| **Education** | MSc Business Analytics, Bayes Business School |
| **Project Path** | `/Users/rajnishpanwar/Desktop/btc_fx_research/` |
| **Goal** | Institutional-grade (World Bank / BoE level) end-to-end research project |
| **Started** | 2026-04-18 |

---

## Research Framework

### Core Question
Can Bitcoin price movements be predicted using FX exchange rate signals, and is this predictability regime-dependent?

### Formal Hypotheses
- **H1**: FX returns have no linear Granger-causal relationship with Bitcoin returns (null = efficient markets)
- **H2**: FX-Bitcoin predictability is stronger during EM currency stress regimes (capital flight channel)
- **H3**: On-chain Bitcoin metrics (exchange flows, hash rate) contain orthogonal predictive information to FX signals

### Novel Contributions
1. Post-ETF structural break analysis (Jan 2024) — tests if Bitcoin's FX relationship changed after institutional adoption
2. EM Capital Flight Index — composite stress indicator built from EM FX pairs
3. Attention-weight visualization on TFT — shows which FX pairs the model attends to in different regimes
4. Regime-conditional evaluation — model performance reported separately per market regime

---

## 10-Step Roadmap

| Step | Name | Status | Completed |
|------|------|--------|-----------|
| 1 | Project Architecture & Setup | ✅ DONE | 2026-04-18 |
| 2 | Data Collection | ✅ DONE | 2026-04-18 |
| 3 | EDA (Research-Grade) | ✅ DONE | 2026-04-18 |
| 4 | Feature Engineering | ✅ DONE | 2026-04-18 |
| 5 | Baseline & Econometric Models | ✅ DONE | 2026-04-18 |
| 6 | ML Models | ✅ DONE | 2026-04-18 |
| 7 | Deep Learning Models | ✅ DONE | 2026-04-18 |
| 8 | Statistical Evaluation | ✅ DONE | 2026-04-18 |
| 9 | Policy Analysis | ⬜ TODO | — |
| 10 | Paper + Dashboard + Pipeline | ⬜ TODO | — |

---

## Step 1 — Architecture (COMPLETED 2026-04-18)

### What Was Built
- Full project directory structure (see folder map below)
- `config/settings.yaml` — all parameters centralised, no magic numbers in code
- `config/assets.yaml` — all data sources, tickers, descriptions
- `environment.yml` — reproducible conda environment
- `Makefile` — `make all` runs full pipeline end-to-end
- `README.md` — written as a research abstract, not a file tree
- `src/` skeleton — all module files with docstrings, ready for implementation
- `.gitignore` — clean git history
- This `SYSTEM_STATE.md` file

### Key Architectural Decisions
| Decision | Rationale |
|----------|-----------|
| `src/` separates logic from notebooks | Code is testable, reusable, not buried in cells |
| `config/settings.yaml` for all params | Reproducible experiments, no magic numbers |
| Raw data is never overwritten | `data/raw/` is append-only; transforms go to `interim/` |
| `Makefile` pipeline | Institutional standard; `make all` = full reproducibility |
| `environment.yml` not `requirements.txt` | Pins Python version + all deps for exact reproduction |

---

## Step 2 — Data Collection (COMPLETED 2026-04-18)

### What Was Built
- `src/data/collect.py` — full production pipeline with 5 collectors:
  - `YahooCollector`: BTC + 14 FX pairs + 6 macro assets via yfinance
  - `FREDCollector`: TED spread, yield curve, HY credit spread via FRED public CSV API
  - `CoinMetricsCollector`: 9 on-chain metrics via CoinMetrics community API (free, no key)
  - `FearGreedCollector`: Crypto Fear & Greed Index via alternative.me API
  - `GoogleTrendsCollector`: BTC search interest via pytrends
  - Collection manifest written to `data/raw/collection_manifest.json`
- `src/data/clean.py` — full cleaning pipeline:
  - Date alignment to common calendar (daily, crypto 7d/week)
  - Missing value handling (ffill+bfill, drop if >5% missing)
  - Outlier detection via Z-score on log returns (|Z|>5 = data error)
  - Log return calculation
  - ADF + KPSS stationarity tests on all series
  - Structural break dummies: ETF era, COVID, Ukraine war
  - Combined dataset: prices + on-chain + sentiment + dummies
  - Data quality report → `results/tables/02_data_quality_report.txt`
- `tests/test_collect.py` — 12 unit tests covering config, returns, stationarity, dummies
- `notebooks/01_data_audit.ipynb` — 9-section audit notebook (imports from src/)

### Key Design Decisions
| Decision | Rationale |
|----------|-----------|
| Log returns (not simple) | Additive, more normal, standard in financial econometrics |
| CoinMetrics free tier | No API key needed; covers 9 key on-chain metrics |
| JSON manifest | Tracks what was collected and when for reproducibility |
| Structural dummies at clean stage | Available to all downstream models as features |
| Z-score >5 for outlier threshold | Catches data errors, not real market moves |

### Data Sources Summary
| Source | Assets | Key Data |
|--------|--------|----------|
| Yahoo Finance | 21 assets | BTC, 14 FX, 6 macro (close prices) |
| FRED | 4 series | TED spread, yield curve, HY spread, USD/EUR |
| CoinMetrics | 9 metrics | Hash rate, active addresses, exchange flows, NVT |
| Alternative.me | 1 index | Fear & Greed Index (0-100 daily) |
| Google Trends | 4 keywords | Bitcoin search volume (weekly → daily interpolated) |

---

## Step 4 — Feature Engineering (COMPLETED 2026-04-18)

### What Was Built
- `src/features/build.py` — full feature pipeline (9 feature groups + targets):

**INTERNAL DETERMINANTS (Bitcoin-specific)**
- Lagged BTC returns (lags 1,2,3,5,10,21)
- Rolling mean/std/skew/kurtosis (windows 5,10,21,63)
- Lagged realised volatility (21-day, lags 1–21)
- Price vs moving average ratio (MA 5,10,21,63,200)
- Momentum (21d, 63d, 252d)
- Volatility ratios (5/21, 21/63)

**EXTERNAL DETERMINANTS (FX + Macro + On-Chain + Sentiment)**
- FX lagged returns + rolling stats (14 pairs × 6 lags × 4 windows)
- PCA currency factors (4 orthogonal factors, fitted on train only)
- Carry trade differentials (3 pairs)
- EM Capital Flight Index (novel contribution — composite EM stress)
- Macro features (VIX, S&P500, Gold, Oil, DXY, Yield Curve)
- On-chain metrics (hash rate, exchange flows, NVT — from CoinMetrics)
- Sentiment (Fear & Greed, Google Trends)
- Regime indicators (ETF, COVID, Ukraine dummies + BTC trend + vol regime)

**TARGETS (5 variables)**
- btc_return_1d     : 1-day ahead log return
- btc_direction_1d  : Binary direction (1=up, 0=down)
- btc_vol_1d_fwd    : 1-day ahead realised volatility (VOL_1 per Wang et al.)
- btc_vol_7d_fwd    : 7-day ahead realised volatility (VOL_7)
- btc_vol_30d_fwd   : 30-day ahead realised volatility (VOL_30)

**5 FEATURE SETS (key for answering BoE question)**
- internal_only  : BTC autoregressive baseline (benchmark)
- fx_only        : FX features only (answers BoE question in isolation)
- internal_fx    : Internal + FX (does FX add to autoregressive baseline?)
- external_all   : All external features
- full           : All features combined

### Key Design Decisions
| Decision | Rationale |
|----------|-----------|
| Wang et al. internal/external split | Directly mirrors the reference paper; BoE can see the FX contribution clearly |
| PCA fitted on train only | No lookahead bias in factor construction |
| 5 feature sets | Every set answers a different sub-question of the BoE brief |
| RobustScaler per set | Robust to BTC outliers; fitted on train, applied to test |
| 25 unit tests | All tests cover leakage, binary targets, train/test overlap |

---

## Step 8 — Statistical Evaluation (COMPLETED 2026-04-18)

### What Was Built
- `src/evaluation/metrics.py` — full statistical evaluation suite:
  - `compute_all_metrics()`: RMSE, MAE, MAPE, NMSE, DA, IC, MZ-R², bias
  - `dm_test()`: Diebold-Mariano (1995) with Harvey-Leybourne-Newbold (1997) small-sample correction; supports squared/absolute loss, two-sided/one-sided alternatives
  - `dm_test_matrix()`: all pairwise DM tests for N models
  - `bonferroni_correction()`: FWER control (conservative)
  - `bh_correction()`: Benjamini-Hochberg FDR correction (less conservative)
  - `model_confidence_set()`: Hansen, Lunde & Nason (2011) MCS with block bootstrap critical values
  - `bootstrap_ci()`: block bootstrap CI for any scalar metric (preserves temporal dependence)
  - `bootstrap_metrics_table()`: RMSE + DA CIs for all models in one call
  - `mincer_zarnowitz()`: MZ regression with HAC standard errors + joint F-test (alpha=0, beta=1)
  - `encompassing_test()`: Harvey, Leybourne & Newbold (1998) encompassing
  - `granger_causality_test()` + `granger_causality_table()`: Granger (1969) with Bonferroni correction (tests H1)
  - `chow_test()`: Chow (1960) structural break at ETF date
  - `cusum_test()`: Brown-Durbin-Evans (1975) stability test
  - `generate_evaluation_report()`: loads all model results + runs full test suite
  - `run_granger_analysis()`: loads returns.csv, tests all FX pairs → BTC
  - `run_structural_break_analysis()`: Chow test across all saved models
  - `build_summary_table()`: master publication-ready table merging all steps
- `notebooks/07_evaluation.ipynb` — 9-section analysis notebook:
  - Granger causality bar chart (-log10 p-values, H1 decision)
  - DM test heatmap (statistics + p-values)
  - Bootstrap CI forest plot (RMSE + DA with error bars)
  - MCS membership chart
  - MZ β coefficient chart (efficiency test)
  - Chow test table
  - H1/H2/H3 hypothesis summary cell
  - Publication-ready Table 1
- `tests/test_metrics.py` — 35 unit tests in 8 classes

### Key Design Decisions
| Decision | Rationale |
|----------|-----------|
| HLN correction on DM test | Small-sample DM is over-sized; HLN adjustment is standard in forecasting papers |
| Block bootstrap (not iid) | Financial returns have serial dependence — iid bootstrap is invalid |
| Both Bonferroni and BH | Bonferroni controls FWER (conservative, more publishable); BH reduces false negatives |
| MCS over pairwise tests | MCS accounts for data snooping bias; single standard in forecasting literature |
| HAC standard errors in MZ | Heteroskedastic + autocorrelated forecast errors are standard for financial time series |

---

## Step 7 — Deep Learning Models (COMPLETED 2026-04-18)

### What Was Built
- `src/models/dl.py` — full DL pipeline:
  - `LSTMForecaster`: 2-layer stacked LSTM, dropout, AdamW + ReduceLROnPlateau, early stopping
  - `GRUForecaster`: 2-layer stacked GRU (leaner LSTM alternative)
  - `PatchTSTForecaster`: Patch Time Series Transformer (Nie et al. 2023) — divides sequence into non-overlapping patches, treats each as a transformer token; captures local temporal patterns at coarser granularity
  - `train_model()`: generic training loop with val early stopping, gradient clipping
  - `run_dl_walkforward()`: walk-forward evaluation, refits on step boundaries
  - `run_tft_walkforward()`: TFT via pytorch-forecasting (conditional on install)
  - `run_nhits_walkforward()`: N-HiTS via neuralforecast (conditional on install)
  - `run_deep_ensemble()`: 5-seed ensemble, returns mean + std uncertainty
  - `extract_patchtst_attention()`: extracts mean attention matrix over test set
  - `attention_by_regime()`: computes attention matrices split by regime label
  - `evaluate_all_dl_models()`: LSTM + GRU + PatchTST (+ TFT/NHITS if available) × 2 targets
  - `run_attention_analysis()`: saves global + regime attention to pkl
  - `run_deep_ensemble_pipeline()`: 5-seed LSTM ensemble with uncertainty CSV
  - `run_dl_regime_evaluation()`: PatchTST × ETF era / vol regime
- `notebooks/06_dl.ipynb` — 9-section analysis notebook:
  - DL vs ML benchmark comparison table + bar chart
  - Volatility forecasting RMSE
  - PatchTST attention heatmaps (global + per regime)
  - Pre vs Post ETF attention difference matrix (novel visualisation)
  - Deep ensemble uncertainty band chart
  - Regime-conditional DA (DL vs ML overlay)
  - Rolling 63-day directional accuracy over time

### Key Design Decisions
| Decision | Rationale |
|----------|-----------|
| PatchTST over vanilla ViT | 2023 SOTA for time series; patches reduce sequence length for attention |
| Attention per regime (novel) | Shows WHICH temporal lags model uses in each regime — interpretable contribution |
| 5-seed deep ensemble | Distribution-free uncertainty without parametric assumptions |
| Gradient clipping (max_norm=1.0) | Prevents exploding gradients in LSTM on volatile BTC returns |
| Refit at every walk-forward boundary | Financially rigorous; prevents stale model drift |
| TFT/N-HiTS conditional on install | Graceful degradation — core models (LSTM/GRU/PatchTST) don't require heavy deps |

---

## Step 6 — ML Models (COMPLETED 2026-04-18)

### What Was Built
- `src/models/ml.py` — full ML pipeline:
  - `compute_ml_metrics()`: RMSE, MAE, R², DA, IC (regression); Accuracy, ROC-AUC (classification)
  - `optimise_hyperparams()`: Optuna TPE sampler × 5 objectives (RF, XGBoost, LightGBM, CatBoost) with TimeSeriesSplit CV
  - `run_ml_walkforward()`: reuses WalkForwardEngine; refits model at every step boundary
  - `compute_shap_values()`: TreeExplainer with interventional perturbation
  - `shap_by_regime()`: mean |SHAP| per feature group split by regime label
  - `shap_group_summary()`: aggregates feature importance by prefix group (INT_ / EXT_FX_ / etc.)
  - `SplitConformalRegressor`: split conformal prediction intervals with marginal coverage guarantee
  - `evaluate_by_regime()`: breaks out any metric by regime label (ETF era, vol, EM stress)
  - `build_stacking_ensemble()`: Ridge meta-learner stacking over tree base learners
  - `evaluate_all_ml_models()`: 4 feature sets × 4 targets × 4 models + MLflow logging
  - `run_shap_analysis()`: global + regime-conditional SHAP on full feature set
  - `run_conformal_intervals()`: coverage table at alpha 0.20/0.10/0.05
  - `run_regime_conditional_evaluation()`: ETF era / vol regime / EM stress (tests H2)
  - `run_stacking_ensemble()`: walk-forward stacking evaluation
- `notebooks/05_ml.ipynb` — 10-section analysis notebook:
  - Feature set comparison bar chart (annotated FX % improvement)
  - Direction accuracy chart vs 50% random baseline
  - SHAP beeswarm (top 20 features) + group importance bar chart
  - Regime-conditional SHAP (pre/post ETF)
  - Conformal coverage calibration chart
  - H2 test bar chart (EM stress vs calm regime DA)
  - Stacking vs best single model comparison
- `tests/test_ml.py` — 30 unit tests in 9 classes:
  - TestRegressionMetrics (6 tests), TestClassificationMetrics (3 tests)
  - TestModelBuilder (4 tests), TestWalkForwardML (3 tests)
  - TestSHAPGroupSummary (5 tests), TestConformalPrediction (4 tests)
  - TestRegimeEvaluation (4 tests), TestStackingEnsemble (3 tests)
  - TestOptunaHPO (4 tests)

### Key Design Decisions
| Decision | Rationale |
|----------|-----------|
| Optuna TPE with TimeSeriesSplit | Prevents lookahead bias in HPO; TPE converges faster than random search |
| SHAP TreeExplainer (interventional) | Correctly handles correlated features; no coalitional assumption |
| Split conformal (inductive CP) | Distribution-free coverage guarantee; no parametric assumptions |
| Ridge meta-learner in stacking | Regularised; prevents stacking from overfitting on small calibration set |
| 4 feature sets in ML eval | Directly mirrors econometric step; allows apples-to-apples comparison |
| Regime-conditional evaluation | Required to test H2; global metrics can mask regime heterogeneity |

---

## Step 5 — Baseline & Econometric Models (COMPLETED 2026-04-18)

### What Was Built
- `src/models/econometric.py` — full econometric model suite:
  - `compute_metrics()`: RMSE, MAE, MAPE, NMSE, DA (directional accuracy), IC (Spearman)
  - `WalkForwardEngine`: expanding-window splits, initial_size=756, step=21
  - **Baselines**: NaiveModel (last value), HistoricalMeanModel, RandomWalkModel
  - `run_arima_walkforward()`: AR(5,0,0) auto-regressive baseline
  - `run_garch_walkforward()`: GARCH(1,1) via arch package — volatility benchmark
  - `run_arimax_walkforward()`: ARIMA + FX exogenous — **core BoE test**
  - `run_var_walkforward()`: VAR with AIC lag selection — multi-variate
  - `run_linear_walkforward()`: generic for Ridge / Lasso / ElasticNet
  - `evaluate_all_models()`: runs all models × 3 feature sets × 4 targets
  - `run_lasso_feature_selection()`: LassoCV, groups coefficients by INT_/FX/MACRO/etc.
  - `main()`: prints "KEY FINDING — Does FX add value beyond internal baseline?"
- `notebooks/04_econometric.ipynb` — 9-section analysis notebook:
  - ARIMA vs ARIMAX comparison (annotated % improvement = BoE answer)
  - Lasso coefficient bar chart by feature group (colour-coded)
  - Internal vs External feature set comparison bar chart

### Key Design Decisions
| Decision | Rationale |
|----------|-----------|
| Walk-forward, not rolling window | Expanding window is standard for financial forecasting papers |
| ARIMAX as the core BoE test | Directly adds FX as exogenous to AR — shows marginal FX contribution |
| GARCH(1,1) as vol benchmark | Standard in financial econometrics; Wang et al. use this |
| Lasso for feature selection | Shrinks irrelevant FX coefficients to zero; interpretable |
| 3 feature sets in evaluation | internal_only vs fx_only vs internal_fx answers the BoE question |

---

## Step 3 — EDA (COMPLETED 2026-04-18 — see above)

### Plan
- **Assets**: Bitcoin (BTC-USD), 14 FX pairs, 4 macro controls, on-chain metrics, sentiment
- **Sources**: Yahoo Finance (prices), FRED (macro), Glassnode/CoinMetrics (on-chain), Google Trends (sentiment)
- **Frequency**: Daily (primary), hourly (stretch goal)
- **Window**: 2017-01-01 to 2025-12-31
- **Structural break point**: 2024-01-10 (Bitcoin ETF approval)

### Assets to Collect
**FX Pairs (14)**: EURUSD, GBPUSD, USDJPY, USDCHF, USDBRL, USDZAR, USDTRY, USDINR, USDMXN, AUDUSD, USDCAD, USDNOK, USDNZD, USDRUB

**Macro (4)**: Gold (GC=F), Oil/WTI (CL=F), S&P 500 (^GSPC), VIX (^VIX)

**On-Chain (target)**: Hash rate, Active addresses, Exchange inflows/outflows, SOPR

**Sentiment**: Google Trends BTC search volume, Crypto Fear & Greed Index

---

## Folder Structure

```
btc_fx_research/
├── SYSTEM_STATE.md          ← YOU ARE HERE
├── README.md
├── Makefile
├── environment.yml
├── .gitignore
│
├── config/
│   ├── settings.yaml        ← all parameters
│   └── assets.yaml          ← all tickers + sources
│
├── data/
│   ├── raw/                 ← never modified after download
│   ├── interim/             ← cleaned, not yet feature-engineered
│   └── processed/           ← model-ready data + scalers
│
├── src/
│   ├── data/
│   │   ├── __init__.py
│   │   ├── collect.py       ← data fetching (Step 2)
│   │   └── clean.py         ← cleaning pipeline (Step 2)
│   ├── features/
│   │   ├── __init__.py
│   │   └── build.py         ← feature engineering (Step 4)
│   ├── models/
│   │   ├── __init__.py
│   │   ├── econometric.py   ← GARCH, DCC-GARCH, MS-VAR (Step 5)
│   │   ├── ml.py            ← RF, XGBoost, LightGBM (Step 6)
│   │   └── dl.py            ← TFT, N-HiTS, ensemble (Step 7)
│   ├── evaluation/
│   │   ├── __init__.py
│   │   └── metrics.py       ← DM test, MCS, bootstrap (Step 8)
│   └── visualization/
│       ├── __init__.py
│       └── plots.py         ← all plotting functions
│
├── notebooks/
│   ├── 01_data_audit.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_features.ipynb
│   ├── 04_econometric.ipynb
│   ├── 05_ml.ipynb
│   ├── 06_dl.ipynb
│   ├── 07_evaluation.ipynb
│   └── 08_policy_analysis.ipynb
│
├── results/
│   ├── figures/
│   ├── tables/
│   └── models/
│
├── paper/
│   └── btc_fx_research.pdf  ← final paper (Step 10)
│
├── app/
│   └── dashboard.py         ← Streamlit app (Step 10)
│
└── tests/
    ├── test_collect.py
    ├── test_features.py
    └── test_metrics.py
```

---

## Key Decisions Log

| Date | Decision | Reason |
|------|----------|--------|
| 2026-04-18 | Start fresh (new repo) | Old project had poor modularity, magic numbers, missing tests |
| 2026-04-18 | Target ML Engineer / DS roles | User background: MSc Bayes + IDCG internship (Tender Radar system) |
| 2026-04-18 | Use conda environment.yml | Stronger reproducibility than requirements.txt alone |
| 2026-04-18 | 3 formal hypotheses | Frames project as research, not just an ML exercise |

---

## How to Resume After Context Loss

1. Read this file top to bottom
2. Check the Roadmap table for current step
3. Read the relevant step's section for what's planned
4. Check `src/` and `notebooks/` to see what's already implemented
5. Continue from where the last completed step left off
