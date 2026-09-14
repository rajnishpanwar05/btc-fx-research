# Bitcoin-FX Predictability: Regime-Dependent Information Transmission

MSc Applied Research Project (SMM799) — Bayes Business School, City St George's,
University of London. In collaboration with the Bank of England.
Supervisor: Dr. Yijun Wang.

**Author:** Rajnish Panwar
**Status:** Under active rebuild. The codebase runs and its 122 tests pass, but all
reported results are being regenerated from scratch and should be treated as pending. [TO BE UPDATED]

---

## Abstract

This project asks whether movements in foreign exchange rates carry predictive information
for Bitcoin returns and volatility, and whether any such predictability depends on the market
regime. Using daily data over [DATE RANGE] across [N ASSETS] assets, it compares econometric,
machine-learning, and deep-learning forecasts under a common walk-forward protocol, and tests
three hypotheses: whether FX adds information beyond Bitcoin's own history, whether that
information varies across regimes such as emerging-market currency stress and the post-ETF
period, and whether on-chain metrics contribute beyond FX and macro signals. Results are
evaluated with Diebold-Mariano tests, the Model Confidence Set, and block-bootstrap confidence
intervals, and reported separately by regime. [RESULT PENDING]

---

## The Research Question

**Do movements in foreign exchange rates carry information about where Bitcoin is
heading next, and does the answer depend on the state of the market?**

Currencies and Bitcoin trade in overlapping global markets. Both respond to shifts in risk
appetite, US dollar strength, and cross-border capital flows. If capital leaves a fragile
emerging-market currency, some of it may move toward alternative assets such as Bitcoin. If
the dollar strengthens broadly, both FX pairs and dollar-priced Bitcoin may react to that
pressure.

This project asks whether those connections are strong and regular enough that yesterday's
exchange-rate movements help forecast Bitcoin, or whether, as market-efficiency arguments
would suggest, any useful information is already reflected in Bitcoin's own price.

Two outcomes are studied:

- **Returns:** the direction and size of Bitcoin's next price move. Returns in liquid markets
  are noisy and difficult to forecast, so any genuine signal is expected to be small.
- **Volatility:** how much Bitcoin moves, regardless of direction. Volatility tends to cluster,
  meaning turbulent days often follow turbulent days, so it is usually more forecastable than
  returns and directly relevant to risk management.

### Why Regime-Dependent?

A *regime* is a distinct market environment: calm versus turbulent periods, emerging-market
currency stress versus normal conditions, or the period before versus after US spot Bitcoin
ETFs were approved in January 2024.

A relationship that is weak on average may become stronger in one regime and disappear in
another. Reporting only full-sample results can hide this, so the project evaluates model
performance separately across market regimes.

## How This Relates to Existing Research

Positioning matters here, because a closely related result already exists and this project
must not be mistaken for a replication of it.

**On direction.** Feng and Zhang (2023) find that *Bitcoin prices predict nominal exchange
rates*, in and out of sample. Their theoretical model treats exchange rates as a fundamental
of Bitcoin, but their empirical test runs Bitcoin → FX. This project tests the **reverse
empirical direction, FX → Bitcoin** — the direction their theory implies but does not
examine. If this project finds little FX → Bitcoin predictability, that is a coherent finding
rather than a failure: it would suggest information flows predominantly in the direction Feng
and Zhang document.

**On the emerging-market channel.** The mechanism behind H2 has institutional support.
European Central Bank research finds that depreciation of emerging-market currencies is
associated with increased Bitcoin trading, while advanced-economy currencies show no
comparable effect, and IMF work documents crypto as a venue for capital flight where capital
controls bind. One caveat is carried carefully through this project: that literature measures
*trading volume*, whereas this project forecasts *returns and volatility*. It supports the
economic mechanism, not the specific prediction target.

**On the ETF break.** That the January 2024 approval marked a structural change is already
documented, including a sharp rise in the explanatory power of conventional factor models for
Bitcoin and evidence of liquidity segmentation. This project therefore does not claim to
discover the break. It asks the narrower question of whether the break extends to the
**FX transmission channel** specifically, which prior work has not tested.

**On regime methodology.** Much of the Bitcoin regime literature infers regimes from the data
using Markov-switching, MS-GARCH, or hidden Markov models. Where this project currently uses
externally defined regimes (volatility thresholds, a stress percentile, an ETF date), that is
a deliberate simplification and a known limitation, noted in *Assumptions* below.

## Hypotheses

- **H1 — Incremental FX information.** FX returns add no predictive information for Bitcoin
  beyond what Bitcoin's own past returns and volatility already provide. This is the
  efficient-markets null; the analysis tests whether the data rejects it. Because the
  comparison is always against a Bitcoin-only baseline, any FX contribution measured here is
  *marginal*, not gross.
- **H2 — Regime dependence.** Whatever FX-Bitcoin predictability exists is not constant. It
  strengthens or weakens across market regimes, with particular interest in emerging-market
  currency stress episodes.
- **H3 — Incremental on-chain information.** Bitcoin's on-chain metrics, such as hash rate,
  exchange flows, and network activity, add predictive information beyond what FX and
  macro-financial signals already capture.

## Research Contributions

These are contributions of research design and empirical evidence. They are not claims that
the statistical or machine-learning methods themselves are new.

1. **Testing the less-examined direction.** Existing work establishes Bitcoin → FX
   predictability. This project tests FX → Bitcoin under a like-for-like forecasting protocol.

2. **A constructed emerging-market stress measure.** A composite index built from
   emerging-market currency pairs, used to identify capital-flight episodes and to condition
   model evaluation on them. Its construction is motivated by the ECB and IMF findings above;
   whether it carries predictive value is itself part of what the results test.

3. **The ETF approval as a candidate break in the FX channel.** The structural break itself is
   established in the literature. The question asked here is whether it extends to the
   FX-Bitcoin relationship, tested formally rather than assumed. [RESULT PENDING]

4. **Regime-conditional evaluation throughout.** Every model is benchmarked separately by
   regime rather than only through whole-sample averages that can mask heterogeneity.

5. **Interpretability as diagnosis, not proof.** SHAP values and attention weights are used to
   inspect which inputs models rely on in each regime. They help explain model behaviour; they
   do not establish causal relationships.

## Data

Daily data over [DATE RANGE], covering [N ASSETS] assets. [TO BE UPDATED once the collection
pipeline is rerun and verified.]

| Source | What It Provides | Access |
|--------|------------------|--------|
| Yahoo Finance (`yfinance`) | Bitcoin, FX pairs, and macro assets | [ACCESS DATE] |
| FRED | Credit and rates indicators, such as yield curve and credit spreads | [ACCESS DATE] |
| CoinMetrics community API | On-chain metrics: hash rate, active addresses, exchange flows | [ACCESS DATE] |
| Alternative.me | Crypto Fear & Greed Index | [ACCESS DATE] |
| Google Trends (`pytrends`) | Bitcoin search interest | [ACCESS DATE] |

**On access dates.** These sources are *dynamic*: the same query issued a year later can
return different values, because histories get revised, tickers change, and APIs are
rebuilt. A study that does not record when data was pulled cannot be reproduced even in
principle, so every collection run writes a manifest to
`data/raw/collection_manifest.json`.

Raw downloads are append-only in `data/raw/` and are never modified. Every transformation
writes to `data/interim/` or `data/processed/`, so any result can be traced back to its
inputs. The raw data currently in the repository spans 2017-01-01 to 2025-12-30; the rebuild
will re-collect and may extend this window.

## Pipeline

```mermaid
flowchart TD
    A["Raw data<br/>Yahoo · FRED · CoinMetrics<br/>Alternative.me · Google Trends"] --> B["Cleaning<br/>calendar alignment · missing values<br/>outliers · log returns · stationarity"]
    B --> C["Feature engineering<br/>9 feature groups<br/>→ nested feature sets"]
    C --> D{"Model families"}
    D --> E["Econometric<br/>ARIMA · ARIMAX<br/>GARCH · VAR"]
    D --> F["Machine learning<br/>RF · XGBoost<br/>LightGBM · stacking"]
    D --> G["Deep learning<br/>LSTM · GRU<br/>PatchTST"]
    E --> H["Walk-forward evaluation<br/>expanding window, periodic refit"]
    F --> H
    G --> H
    H --> I["Statistical testing<br/>Diebold-Mariano · Model Confidence Set<br/>bootstrap CIs · Granger · Chow"]
    I --> J["Outputs<br/>tables · figures · paper · dashboard"]
```

The nested feature sets are what make the central question answerable: by starting from a
Bitcoin-only baseline and adding one information block at a time, the marginal value of each
source can be isolated. The comparison that matters is always:

**Does adding FX improve on Bitcoin's own history?**

## Methods Used

Three model families are compared on identical data, features, and evaluation protocols, so
differences in performance reflect the models rather than the setup.

| Family | Models | Why Included |
|--------|--------|--------------|
| Econometric | ARIMA, ARIMAX, VAR, GARCH, regularised regressions | Interpretable baselines; ARIMAX directly tests FX as an added input |
| Machine learning | Random forest, gradient boosting [TO BE UPDATED], stacking ensemble | Captures non-linear relationships; supports SHAP-based interpretation |
| Deep learning | Recurrent networks and transformer-based models [TO BE UPDATED] | Tests whether sequence models extract structure simpler models miss |

Simple models are evaluated first, and more complex ones are only credited if they beat them.
A model that cannot outperform a historical mean has not earned its complexity.

### Evaluation Framework

Financial time series make it easy to fool yourself, so the evaluation is built around
preventing **lookahead bias** — letting a model use information that would not have been
available at the moment of forecast.

- **Walk-forward validation.** Models train on an expanding window of past data and forecast
  strictly out-of-sample, refitting periodically. Scalers and factor decompositions are fitted
  on training data only.
- **Diebold-Mariano tests** with small-sample correction, to check whether the difference
  between two models' forecast errors is statistically meaningful rather than luck.
- **Model Confidence Set**, which identifies the group of models that cannot be statistically
  separated from the best performer — a more honest summary than naming a single winner.
- **Block bootstrap confidence intervals**, which estimate uncertainty while preserving the
  serial dependence present in financial returns.
- **Granger causality** (for H1) and a **Chow structural-break test** at the ETF approval date.
- **Multiple-testing corrections**, because testing many currency pairs at once will produce
  apparently significant results by chance if left uncorrected.

## Results

[RESULT PENDING — this section will be completed once the rebuilt pipeline has been rerun
end-to-end on verified data.]

| Question | Headline Result |
|----------|-----------------|
| H1 — does FX add information beyond Bitcoin's own past? | [RESULT PENDING] |
| H2 — does predictability differ across regimes? | [RESULT PENDING] |
| H3 — do on-chain metrics add information beyond FX and macro? | [RESULT PENDING] |
| Best return model | [MODEL] — RMSE [VALUE], directional accuracy [VALUE] |
| Best volatility model | [MODEL] — RMSE [VALUE] |
| Structural break at ETF approval? | [RESULT PENDING] |

Detailed tables and figures will be written to `results/tables/` and `results/figures/`.

## Repository Structure

```text
btc_fx_research/
├── config/      # Experiment settings and asset definitions (see docs/config_audit.md)
├── data/        # raw/ (append-only downloads) · interim/ (cleaned) · processed/ (model-ready)
├── src/         # Core logic: data, features, models, evaluation, plots
├── notebooks/   # Readable analysis notebooks that import from src/
├── results/     # Tables, figures, and saved model outputs
├── app/         # Streamlit dashboard for exploring results
├── paper/       # Dissertation source and compiled PDFs
└── tests/       # pytest suite for leakage checks and regression protection
```

The separation is deliberate. Notebooks show and explain the analysis; the logic lives in
`src/`, where it can be tested, reused, and reviewed. Nothing that affects a result should
exist only inside a notebook cell.

## Quickstart

The repository currently runs under a Python 3.11 virtual environment:

```bash
python3.11 -m venv .venv311
source .venv311/bin/activate
pip install -r requirements.txt   # [TO BE UPDATED — see note below]
pytest                            # verify the environment before anything else
```

A conda specification is also provided:

```bash
make setup
conda activate btc_fx_research
make all          # run the full pipeline
make dashboard    # launch the Streamlit dashboard
```

**Before trusting any output**, confirm that the test suite passes, that data sources still
resolve, and that dependencies install cleanly. Two optional dependencies (CatBoost and
MLflow) are referenced by the code but may not be installed; the code degrades gracefully
without them, which means any model or tracking that depends on them will silently not run.
Results in this repository are provisional until the full pipeline has been rerun. [TO BE UPDATED]

## Reproducibility

The project is structured so that someone else, including a future version of the author, can
regenerate every result:

- **Configuration over code — partially achieved, and documented honestly.** The study window,
  train/test dates, feature lags and windows, PCA components, and the walk-forward schedule are
  read from `config/settings.yaml`. Many other parameters — model hyperparameters, evaluation
  settings, regime thresholds — are currently hardcoded in `src/`, and `settings.yaml` marks
  those explicitly as **NOT WIRED** rather than implying control it does not have. Wiring them
  is tracked in `REBUILD_PLAN.md`; the full audit is in [`docs/config_audit.md`](docs/config_audit.md).
- **Recorded environment.** `environment.yml` captures the dependency set; exact package
  versions should be recorded alongside any reported result.
- **Data provenance.** Each collection run writes `data/raw/collection_manifest.json` with
  sources and timestamps, because the upstream data is dynamic.
- **One-command pipeline.** `make all` runs collection through evaluation in order.
- **Tests.** The pytest suite guards against leakage and regression bugs, including train/test
  overlap and scalers fitted on the wrong split.
- **Saved artifacts.** Intermediate datasets, model outputs, and result tables are written to
  disk at each stage, so any step can be inspected or rerun in isolation.

## Assumptions and Design Choices

Stating these openly is part of the method. Each is a decision that could reasonably have been
made differently, and each shapes the results.

- **Daily frequency.** The analysis uses daily data. Any relationship that operates
  intraday — plausible for markets this liquid — would not be visible here.
- **Log returns.** Returns are computed in logs, which is standard for financial time series
  but assumes multiplicative rather than additive dynamics.
- **Externally defined regimes.** Regimes are currently set by thresholds and dates rather
  than estimated from the data. This is transparent and easy to interpret, but it imposes the
  researcher's judgement about when a regime begins. Much of the Bitcoin literature estimates
  regimes instead, using Markov-switching or hidden Markov models. This is a known limitation
  and a target for future work.
- **A single structural break date.** January 2024 is treated as the candidate break. Other
  plausible breaks — COVID in March 2020, the 2022 exchange failures — are handled as control
  dummies rather than as separately tested breaks.
- **Linear Granger causality.** The H1 test is linear. A non-linear relationship between FX
  and Bitcoin could exist and go undetected by it.
- **Forecast horizons.** The focus is short-horizon (one-day-ahead, with some multi-day
  volatility targets). Longer horizons may behave differently.
- **Survivorship and coverage.** The asset universe is fixed in advance and covers currencies
  with continuous data availability, which excludes some of the most stressed currencies —
  precisely the ones H2 is most interested in.

## Research Caution

Financial prediction is noisy, and that uncertainty is part of the research design rather than
a disclaimer:

- Asset returns are dominated by noise. Even genuine predictive signals are usually small, and
  apparent performance can arise by chance.
- Results should be read statistically, using confidence intervals and multiple-testing
  corrections, rather than as isolated point estimates.
- Predictive performance in a backtest does not imply a profitable trading strategy.
  Transaction costs, slippage, and future regime shifts can erase or reverse paper gains.
- Regime subsamples, especially stress episodes, are small by nature. Regime-conditional
  findings should be interpreted with corresponding care.
- Statistical predictability is not causation. Granger causality tests forecasting precedence,
  not economic cause.
- Nothing in this repository constitutes investment advice.

## References

Key works this project is positioned against. A full bibliography is maintained in `paper/`.

- Feng, W. & Zhang, Z. (2023). Currency exchange rate predictability: The new power of Bitcoin
  prices. *Journal of International Money and Finance*, 132.
- European Central Bank, Working Paper 2868. *Global and local drivers of Bitcoin trading
  vis-à-vis fiat currencies.*
- International Monetary Fund, Working Paper 2024/133. *Crypto as a Marketplace for Capital
  Flight.*
- Diebold, F.X. & Mariano, R.S. (1995). Comparing predictive accuracy. *Journal of Business &
  Economic Statistics*, 13(3).
- Hansen, P.R., Lunde, A. & Nason, J.M. (2011). The Model Confidence Set. *Econometrica*, 79(2).

## License

Academic research — Bayes Business School, City St George's, University of London.
