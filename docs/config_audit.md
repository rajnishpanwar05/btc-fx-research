# Configuration Audit — Phase 3

> Written 2026-09-05. Evidence for every claim was produced by grepping the source tree;
> the commands are given so any of it can be re-checked.

---

## The headline finding

`README.md` and `SYSTEM_STATE.md` both state the project's core architectural principle:

> *"All parameters live here. No magic numbers in code."*

**That is not true.** Most of `config/settings.yaml` is never read by anything. The magic
numbers are in the code; the YAML file is largely a facade that *looks* like configuration.

This matters more than a tidiness complaint. It means:

1. **A reader is misled.** Someone — including future-you — reads `em_stress_percentile: 75`,
   changes it to 80, reruns, and gets identical results. Silently. Nothing errors.
2. **The reproducibility claim is weakened.** Publishing the config alongside results implies
   the config determines the results. Here it mostly does not.
3. **A reviewer who greps will find this in two minutes**, and it undermines the credibility of
   the rigour claims that are genuinely true.

### The evidence

```bash
grep -rhno 'cfg\[[^]]*\]\(\[[^]]*\]\)*' src/*.py src/*/*.py | sed 's/^[0-9]*://' | sort -u
```

Every configuration key the source actually reads — the complete list:

| Read by code | |
|---|---|
| `project.random_seed` | ✅ |
| `data.start_date`, `end_date`, `structural_break_date` | ✅ |
| `data.train_end_date`, `test_start_date` | ✅ |
| `data.max_missing_pct`, `min_observations` | ✅ |
| `features.return_lags`, `rolling_windows`, `pca_n_components` | ✅ |
| `features.carry_trade_pairs`, `momentum_windows` | ✅ |
| `models.walkforward.initial_train_size`, `step_size`, `min_train_size` | ✅ |

**That is 15 keys.** Everything else in the file — roughly three quarters of it — is inert:

| Never read | What it pretends to control |
|---|---|
| **the entire `regimes:` block** | `n_regimes`, `vix_low_threshold`, `vix_high_threshold`, `em_stress_percentile`, `ms_var_states` |
| **the entire `models.econometric:` block** | `arima_max_p`, `arima_max_q`, `var_max_lags`, `garch_p`, `garch_q`, `dcc_garch_lags`, `ms_var_lags` |
| **all model hyperparameter blocks** | `random_forest`, `xgboost`, `lightgbm`, `tft`, `nhits` |
| **the entire `evaluation:` block** | `bootstrap_n_samples`, `mcs_confidence`, `granger_max_lags`, `bonferroni_correction`, `significance_level`, `metrics` |
| **the entire `visualization:` block** | `dpi`, `style`, `palette`, `figsize_*`, `save_path` |
| misc | `features.volatility_window`, `data.frequency`, `data.fill_method`, path keys |

---

## 🔴 A real leakage bug, found while tracing this

Tracing where `em_stress_percentile` *should* have been used led to `src/features/build.py`:

```python
# Extreme stress dummy (top 10th percentile of stress)
stress_thresh = em_stress.quantile(0.90)
frames.append((em_stress > stress_thresh).astype(int).rename("EXT_EM_stress_extreme"))
```

Two problems, one of them serious.

**1. The value disagrees with the config.** `settings.yaml` says `em_stress_percentile: 75`
(top 25%). The code hardcodes `0.90` (top 10%). The config value is not merely unread — it is
*contradicted*. This also explains the small stress sample (~39 observations) noted earlier:
the regime is far narrower than the config implies.

**2. The threshold is computed on the full sample — this is lookahead bias.** `em_stress` spans
the entire dataset, and the train/test split happens later (`build.py:741`). So the quantile is
computed using test-period data, and `EXT_EM_stress_extreme` therefore encodes information that
would not have been available at forecast time.

**Why this one stings.** The same file gets it *right* elsewhere — the PCA block explicitly
fits on training data only:

```python
# Fit PCA on training data only (to avoid lookahead)
train_end = pd.Timestamp(cfg["data"]["train_end_date"])
pca.fit(fx_returns.loc[train_idx])
```

So the author knew the principle and applied it in one place and not the other. And the
122-test suite — which contains explicit leakage guards — did not catch it.

**Why it matters beyond one column.** `EXT_EM_stress_extreme` is the exact feature used to
define the EM stress regime for H2 (`src/models/ml.py:882`). So the H2 regime split itself is
contaminated. The practical magnitude is probably small — one binary column among 329–384, and
adding 730 observations shifts a quantile only slightly — but "probably small" is not a
standard this project should accept, and H2 is the hypothesis it touches.

**Action:** compute the threshold on the training window only. Assigned to **Phase 5**
(features), with a regression test that fails if any feature statistic is fitted on the full
sample. Recorded in `REBUILD_PLAN.md`.

---

## The five known problems — decisions

### 1. The train/test split sits exactly on the structural break

```yaml
train_end_date: "2023-12-31"
test_start_date:  "2024-01-01"
structural_break_date: "2024-01-10"   # spot ETF approval
```

The static split trains only on pre-ETF data and tests only on post-ETF data. If test
performance is poor, two explanations cannot be separated: the model is bad, or the market
changed. Worse, H2 asks whether predictability differs pre- versus post-ETF — but under this
split "pre" is the training set and "post" is the test set, so that comparison is really
in-sample fit versus out-of-sample forecasting, which always differ regardless of regime.

**Decision: walk-forward is the authoritative protocol; the static split is demoted to a
diagnostic.** Walk-forward (756-day initial window, 21-day refit, expanding) already learns
from 2017–2023 by the time it reaches the ETF era, so it does not suffer the confound. Any
headline result must come from walk-forward. Static-split numbers may be reported as a
secondary diagnostic and must be labelled as such — the previous findings summary called them
"best static holdout result", which is exactly the framing to avoid promoting.

### 2. `arima_max_q` is never searched

The config offers `arima_max_p: 5` and `arima_max_q: 5`, implying an order search. The code
hardcodes it in the function signature:

```python
def run_arima_walkforward(y, cfg, order: tuple = (5, 0, 0)):
    """AR(5) by default — matches Wang et al. (2023) baseline setup."""
```

Every saved artifact is `arima5,0,0` — a pure AR(5), no moving-average term, ever.

**Decision: keep AR(5), state it honestly, and delete the misleading keys.** A fixed AR(5)
baseline is defensible and matches the reference paper. What is not defensible is a config
that advertises a search which does not happen. If an order search is wanted later, it becomes
a deliberate Phase 6a task with AIC/BIC selection inside the walk-forward loop — never fitted
once on the full sample.

### 3. `em_stress_percentile` is orphaned and contradicted

Covered above. **Decision:** the threshold moves into config and is read by the code, computed
on the training window only. The value question — 75th or 90th percentile — is settled in
Phase 5 on power grounds: the 90th percentile leaves roughly 39 stress observations, which is
too few to test H2 meaningfully. A wider definition trades regime purity for statistical power,
and that trade needs to be made explicitly and recorded, not inherited from a hardcoded literal.

### 4. Dead parameters for models that do not exist

`ms_var_states`, `ms_var_lags`, `dcc_garch_lags` configure Markov-switching and DCC-GARCH
models that are absent from the codebase.

**Decision: do not delete — relocate and mark.** These record genuine design intent, and
Phase 6b is going to build estimated regimes precisely because the literature expects them.
They move to a clearly labelled `# NOT YET IMPLEMENTED` section so they read as a work list
rather than as a description of what exists.

### 5. Nine months of unused data

`end_date: "2025-12-31"`, but the current date is September 2026.

**Decision: extend to the collection date in Phase 4.** More post-ETF observations is exactly
what the underpowered regime tests need. Two constraints: the true end date gets recorded in
the collection manifest with an access date, and extending the sample **after** seeing results
on the shorter one is a form of specification search — so the decision is made now, in advance,
and recorded here.

---

## What Phase 3 changes

1. `config/settings.yaml` is restructured into **WIRED** and **NOT YET WIRED** sections, so the
   file states plainly what it does and does not control. No key that the code reads is altered.
2. `em_stress_percentile` is corrected to `90` to match the code's actual behaviour, and flagged
   for wiring in Phase 5.
3. The misleading `arima_max_p` / `arima_max_q` keys are replaced by an explicit `arima_order`
   that documents the real AR(5) choice.
4. The false "no magic numbers in code" claim is corrected in `README.md`.

**Deliberately not changed in this phase:** no code. Wiring the unread parameters and fixing
the leakage are Phase 4–6 work, done alongside the modules they belong to. Changing config
semantics and code behaviour in the same step would make it impossible to tell which one moved
a result.
