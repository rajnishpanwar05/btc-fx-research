# 2026-09-05 — Phase 2: literature note + sharpened hypotheses

Deliverable: `docs/literature.md`. Phase 2 marked done in `REBUILD_PLAN.md`.

## Primary sources actually read (not just search summaries)
- **ECB WP 2868** — read title page, abstract, non-technical summary directly from the PDF.
  Authors confirmed: **Paola Di Casola, Maurizio Michael Habib, David Tercero-Lucas**.
  Data: P2P trading volumes (LocalBitcoins, Paxful) vs 44 fiat currencies (14 AEs excl. USD +
  30 EMDEs), weekly, Jan 2018 – Apr 2022. Finding: EMDE currency depreciation raises Bitcoin
  trading; advanced-economy currencies show no such effect.
- **IMF WP 2024/133** — authors confirmed: **Clemens M. Graf von Luckner, Robin Koepke,
  Silvia Sgherri** (June 2024). Mechanism runs through *local crypto price premia*; the authors
  stress crypto is a marketplace for capital flight that already occurred, not a new channel.
- **Feng, W. & Zhang, Z. (2023)**, JIMF 132 — abstract only, full text paywalled.

## The finding that reframes the project: the aggregation problem
Both the ECB and IMF channels are measured at the **country-local** level — P2P volumes and
local premia. This project forecasts the **globally priced BTC-USD return**. The mechanism can
be entirely real and still fail to move the world price, because local capital-flight demand is
small relative to global Bitcoin turnover.

Consequence: we now have a *pre-registered theoretical reason* to expect weak FX→BTC return
predictability. A null stops being a disappointment and becomes the substantive result — the
documented micro-channel does not aggregate to macro price predictability. This is recorded in
`CLAUDE.md` as the project's central insight.

## Second new idea: test the ECB asymmetry directly
The ECB result is an asymmetry — EM currencies matter, advanced-economy currencies do not.
Comparing the marginal contribution of the EM currency block vs the AE block is a sharper test
than a regime split alone, and it is a specific prediction the literature makes about our data.
Added to H2.

## Also recorded
- Corroboration for H1: S&P Global reportedly finds no Granger causality DXY → Bitcoin
  (daily correlation ≈ −0.16). **Secondary source only — must verify the primary before citing.**
- Safe-haven literature is contested, and the studies themselves conclude the relationship is
  "episodic, time-varying, restricted to specific regimes" — direct justification for the
  regime-conditional design.
- Outcome-interpretation table agreed BEFORE results exist, so findings cannot be
  reinterpreted opportunistically later.

## Next
Phase 3 — `config/settings.yaml` line by line, resolving the five known problems.
