# 2026-08-29 — README rewritten for accuracy and tone

- Rewrote `README.md` (old version in git history at commit 062d78a).
- Removed unverifiable claims: MS-VAR, DCC-GARCH, Markov-switching states, calendar
  features (none exist in src/); TFT/N-HiTS demoted from "deployed" (no result artifacts).
- Corrected test count 91 → 122; feature sets stated as 8 (36–253 features).
- Replaced empty "Results" table with honest findings: H1 qualified null (0/14 after
  Bonferroni), ~0.5% return RMSE gain within bootstrap CIs, vol predictable from
  internal features only, H2 suggestive but underpowered.
- Softened "In collaboration with" → "with the Bank of England as industry partner".
- Added Limitations section and plain-language glosses (Granger causality, regimes,
  walk-forward).
