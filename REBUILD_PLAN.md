# REBUILD PLAN — end to end

> Written 2026-09-05. The concrete road for rebuilding this project from scratch to the
> highest professional standard, learning every layer, researching every choice.
> Companion to `CLAUDE.md` (rules) and `codex-memory/` (history).

---

## Literature grounding (researched 2026-09-05)

Five findings that change how the project should be framed and built.

**1. The direction of the question is the differentiator.**
The closest paper in this space — Feng, W. & Zhang, Z. (2023), *"Currency exchange rate
predictability: The new power of Bitcoin prices"*, Journal of International Money and Finance,
vol. 132 — runs **Bitcoin → FX** and finds Bitcoin prices predict nominal exchange rates both in-
and out-of-sample. (Authorship verified 2026-09-05; an earlier draft of this file misattributed it.)

Crucially, their *theory* treats **exchange rates as a fundamental of Bitcoin** via a forward-looking
pricing model, while their *empirics* document predictability running BTC → FX. This project tests
the reverse empirical direction, **FX → Bitcoin** — the direction their own theory implies but which
they do not test. That is a genuine, defensible position, and it must be stated explicitly so no
reviewer thinks we replicated a known result. It also gives an H1 null an honest interpretation:
information may simply flow predominantly BTC→FX.

**2. H2's mechanism has strong institutional backing — and it points at EM specifically.**
- ECB Working Paper 2868, *Global and local drivers of Bitcoin trading vis-à-vis fiat currencies*:
  depreciation of **emerging/developing** currencies induces more Bitcoin trading; **advanced-economy
  currencies show no such effect**.
- IMF Working Paper 2024/133, *Crypto as a Marketplace for Capital Flight*: Bitcoin is used to
  circumvent capital controls where they bind.

This is exactly the EM-vs-major asymmetry the EM Capital Flight Index was built to capture, so the
index stops being an ad-hoc construct and becomes a measure with a documented theoretical channel.
**Important caveat:** the ECB result is about *trading volume*, not *returns*. Our project forecasts
returns and volatility. We must not claim the ECB finding supports return predictability — it
supports the mechanism, not the target.

**3. The ETF structural break is already documented — so our contribution must be narrower and sharper.**
Post-approval research finds Bitcoin's factor-model R² jumped from ~0.11 pre-ETF to ~0.30 post-ETF,
plus "structural decoupling" from altcoins and ETF-driven liquidity segmentation. The break itself
is established. Our defensible contribution is therefore **not** "we show the ETF changed Bitcoin"
but "we test whether the break extends specifically to the **FX transmission channel**, which prior
work has not examined."

**4. Our regime methodology is below the literature standard. This is the biggest upgrade available.**
The Bitcoin regime literature uses **Markov-switching / MS-GARCH / hidden Markov / change-point
models** — regimes inferred from the data. This project uses **hand-defined regimes**: VIX above 30,
a calendar dummy for the ETF date, an EM percentile cut. Note that `config/settings.yaml` already
contains `ms_var_states: 2` and `dcc_garch_lags: 1` — the original design intended data-driven
regimes and never built them. Closing this gap does four things at once: matches literature
standard, removes an honesty gap between config and code, replaces arbitrary thresholds with
estimated states, and gives H2 a properly powered test.

**5. Reproducibility standards give a concrete README checklist.**
Recognised guidance asks for: project purpose *and status*; an inventory of code and data;
exact dependency versions; commit hashes or DOIs; **data access dates for dynamic sources**
(critical for us — yfinance is not static); the paper abstract; a **workflow diagram**; a stated
reason for each folder; and documented assumptions. Our README currently lacks the abstract,
the diagram, access dates, and an assumptions section.

---

## The plan

Each phase: **learn it → research the choices → rebuild it → verify it**. No phase starts before
the one before it is verified.

### Phase 0 — Foundation ✅ mostly done
Establish what ground we stand on.
- ✅ Environment verified (Python 3.11.15, `.venv311`)
- ✅ **122/122 tests pass** in ~19s
- ✅ Raw data present, BTC covers 2017-01-01 → 2025-12-30
- ⬜ Decide: install CatBoost + MLflow, or formally drop them from all claims
- ⬜ Delete or regenerate broken `data/processed/feature_set_summary.csv` (`n_test=0`)
- ⬜ Decide: archive April 2026 results to `results/_archive_2026-04/`
- ⬜ Decide: extend data window to 2026 (≈9 months currently unused)

### Phase 1 — README and project framing ← **START HERE**
The README is the argument for the whole project; writing it forces every framing decision.
- Learn what each section of a research README is *for*, and why
- Add: abstract, workflow diagram, data access dates, folder rationale, assumptions
- State the FX→BTC direction explicitly against the BTC→FX literature
- Keep result values as placeholders
- **Output:** a README that survives dissertation review and a GitHub reader

### Phase 2 — Research question, hypotheses, literature ✅ DONE 2026-09-05
- ✅ `docs/literature.md` written — five strands, verified citations, sharpened H1/H2/H3
- ✅ **Key insight found: the aggregation problem.** ECB WP 2868 measures P2P *trading volume*;
  IMF WP 2024/133 measures *local price premia*. Both are country-local. This project forecasts
  the *globally priced* BTC-USD return. The capital-flight mechanism can be entirely real and
  still not move the world price. This gives a principled, stated-in-advance reason to expect
  weak FX→BTC predictability, and converts a null into a substantive finding.
- ✅ New testable prediction identified: ECB finds an **EM vs advanced-economy asymmetry**.
  Comparing the marginal contribution of the EM currency block against the AE block is a sharper
  test than a regime split alone, and it is a prediction the literature makes about our data.
- ✅ Outcome-interpretation table agreed **before** results are seen, so findings cannot be
  reinterpreted opportunistically.
- ⬜ Carry-over: obtain Feng & Zhang full text; verify the primary S&P Global source; read two
  MS-GARCH papers before Phase 6b.

### Phase 3 — Configuration and experimental design ✅ DONE 2026-09-05
Full audit in `docs/config_audit.md`. **All 122 tests still pass; no wired key was altered.**

- 🔴 **Headline finding: the "no magic numbers in code" claim was false.** Only **15 config keys**
  are read by any code. Roughly three quarters of `settings.yaml` — the entire `regimes`,
  `econometric`, `evaluation`, `visualization` and all hyperparameter blocks — is inert. Changing
  those values changes nothing, silently. `settings.yaml` is now split into explicit
  **WIRED** / **NOT WIRED** sections, and the false claim is corrected in `README.md`.
- 🔴 **LEAKAGE BUG FOUND → assigned to Phase 5.** `build.py` computes
  `stress_thresh = em_stress.quantile(0.90)` over the **full sample**, including the test period,
  and the split happens later (`build.py:741`). `EXT_EM_stress_extreme` therefore encodes
  future information — and it is the exact column that defines the H2 stress regime
  (`ml.py:882`). The same file fits PCA on train-only, so the principle was known and applied
  inconsistently, and the 122-test suite did not catch it.
  **Phase 5 must:** compute the threshold on the training window only, wire it to config, and add
  a regression test that fails if any feature statistic is fitted on the full sample.
- ✅ **Decision — walk-forward is authoritative; the static split is a labelled diagnostic.**
  The static split sits exactly on the ETF break, so model quality and regime change are
  confounded, and H2's pre/post comparison degenerates into in-sample vs out-of-sample.
  Headline results come from walk-forward only.
- ✅ **Decision — ARIMA stays AR(5), stated honestly.** `arima_max_p`/`arima_max_q` advertised an
  order search that never ran; replaced by an explicit `arima_order: [5,0,0]`.
- ✅ **Decision — `em_stress_percentile` corrected 75 → 90** to match actual code behaviour. The
  75-vs-90 power trade-off (90th percentile leaves only ~39 stress observations) is decided in
  Phase 5, deliberately and on the record.
- ✅ **Decision — dead MS-VAR/DCC-GARCH keys relocated, not deleted**, under an explicit
  `not_yet_implemented:` block. They are design intent and the Phase 6b work list.
- ✅ **Decision — extend `end_date` to the collection date in Phase 4**, made *in advance* so it
  cannot be a post-hoc specification search.
- ⬜ Carry-over wiring jobs: evaluation params (Phase 7, highest priority — a referee will want
  to vary these), regime thresholds (Phase 5), model hyperparameters (Phase 6).

### Phase 4 — Data
`src/data/collect.py`, `src/data/clean.py`, line by line.
- Provenance, access dates, missingness, outliers, log returns, stationarity (ADF/KPSS)
- Re-collect through 2026 and verify against the paper's 3,286 observations / 21 assets
- **Output:** verified dataset + data quality report

### Phase 5 — Features
`src/features/build.py`, line by line.
- Nine feature groups; nested feature sets that isolate FX's marginal contribution
- Rebuild the EM Capital Flight Index grounded in the ECB/IMF mechanism
- Prove no leakage (train-only scalers and PCA), backed by tests
- **Output:** feature matrices + explicit leakage proof

### Phase 6 — Models, in ladder order
Nothing complex is allowed to impress us until the simple thing has been beaten.
- **6a Baselines and econometric** — naive, historical mean, random walk, ARIMA, ARIMAX, GARCH, VAR
- **6b Regime models (the big upgrade)** — build Markov-switching / MS-GARCH so regimes are
  *estimated*, not assumed. Closes the config-vs-code gap and matches literature standard.
- **6c Machine learning** — RF, XGBoost, LightGBM, stacking, SHAP
- **6d Deep learning** — LSTM, GRU, PatchTST; TFT/N-HiTS only if deps are installed and artifacts confirm they ran
- **Output:** results per stage, each compared against the stage below it

### Phase 7 — Evaluation and statistics
- Diebold-Mariano (HLN), Model Confidence Set, block bootstrap CIs, Mincer-Zarnowitz
- Granger causality (H1), Chow test at the ETF break, regime-conditional breakdowns
- Fix the known DA=1.0 artifact on volatility targets
- **Output:** publication tables with confidence intervals

### Phase 8 — Outputs
- Paper revision, dashboard verification, portfolio polish
- **Output:** dissertation-grade paper + working dashboard + clean public repo

---

## Standing rules
- Results values stay as placeholders until a verified rerun regenerates them
- Every number cited to the file it came from
- Implemented ≠ ran ≠ reported — check artifacts before claiming a model was used
- Update `codex-memory/logs/` and this file's checkboxes as phases complete
