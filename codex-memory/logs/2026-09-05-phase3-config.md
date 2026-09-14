# 2026-09-05 — Phase 3: configuration audit

Deliverable: `docs/config_audit.md`. `config/settings.yaml` restructured.
**122/122 tests still pass; no wired key altered.**

## Headline finding — the architectural claim was false
README and SYSTEM_STATE both claimed *"All parameters live here. No magic numbers in code."*
A grep of every `cfg[...]` access in `src/` shows only **15 keys** are read:
`project.random_seed`; `data.{start_date, end_date, structural_break_date, train_end_date,
test_start_date, max_missing_pct, min_observations}`; `features.{return_lags, rolling_windows,
pca_n_components, carry_trade_pairs, momentum_windows}`; `models.walkforward.{initial_train_size,
step_size, min_train_size}`.

Everything else — the whole `regimes`, `econometric`, `evaluation`, `visualization` blocks and
every hyperparameter block — is inert. Editing it changes nothing, silently. `settings.yaml` is
now split into **PART 1 WIRED** / **PART 2 NOT WIRED**, and README's claim is corrected.

Reproduce with:
`grep -rhno 'cfg\[[^]]*\]\(\[[^]]*\]\)*' src/*.py src/*/*.py | sed 's/^[0-9]*://' | sort -u`

## 🔴 Leakage bug found (assigned to Phase 5)
`src/features/build.py` computes `stress_thresh = em_stress.quantile(0.90)` over the **full
sample**; the train/test split happens later at `build.py:741`. So `EXT_EM_stress_extreme` uses
test-period information — lookahead bias. That column is exactly what defines the H2 stress
regime (`src/models/ml.py:882`), so H2's regime split is contaminated.

Notably the same file fits PCA on train-only ("to avoid lookahead"), so the principle was known
and applied inconsistently — and the 122-test suite, which contains leakage guards, missed it.
Magnitude is probably small (one binary column; a quantile shifts little) but the standard should
not be "probably small".

Also: the code's 0.90 contradicted the config's 75. Config corrected to 90 to match reality.
This explains the ~39-observation stress sample noted earlier.

## Decisions recorded
1. **Walk-forward is the authoritative protocol.** The static split sits on the ETF break, so
   model quality and regime change are inseparable, and H2's pre/post test degenerates into
   in-sample vs out-of-sample. Static numbers are a labelled diagnostic only.
2. **ARIMA stays AR(5)**, stated honestly; the fake `arima_max_p`/`arima_max_q` search keys removed.
3. **`em_stress_percentile` 75 → 90**; the power trade-off decided in Phase 5, on the record.
4. **MS-VAR / DCC-GARCH keys relocated to `not_yet_implemented:`**, not deleted — design intent
   and the Phase 6b work list.
5. **`end_date` extends to the collection date in Phase 4**, decided in advance so it cannot be
   a post-hoc specification search.

## Deliberately NOT done
No code changed. Wiring and the leakage fix belong to Phases 4–7, alongside the modules they
touch — changing config semantics and code behaviour in one step would make it impossible to
attribute any change in results.

## Next
Phase 4 — data layer (`collect.py`, `clean.py`) line by line; re-collect through 2026 and verify
against the paper's 3,286 observations / 21 assets.
