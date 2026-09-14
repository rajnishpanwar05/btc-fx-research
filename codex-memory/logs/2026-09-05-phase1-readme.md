# 2026-09-05 — Phase 1: README rebuilt on researched foundations

## Context
Owner set the mode: full rebuild to the highest professional standard, learning every layer,
researching every choice. Claude wrote `REBUILD_PLAN.md` (8 phases) and started Phase 1.

## Literature research done (web)
- **Feng, W. & Zhang, Z. (2023)**, *Currency exchange rate predictability: The new power of
  Bitcoin prices*, JIMF vol. 132 — runs **BTC → FX**. Their theory treats FX as a fundamental
  of Bitcoin; their empirics test the opposite direction from ours. This project tests
  **FX → BTC**, the direction their theory implies but does not examine.
  ⚠️ Claude initially misattributed this paper to "Bouri et al." from inference, then verified
  and corrected it. Do not cite authorship without checking.
- **ECB WP 2868** — EM currency depreciation drives more Bitcoin trading; advanced-economy
  currencies show no comparable effect. **IMF WP 2024/133** — crypto as a capital-flight venue.
  Both support H2's mechanism. Caveat recorded: they measure *trading volume*, not returns.
- **ETF break already documented** in the literature (factor R² ~0.11 → ~0.30 post-approval,
  liquidity segmentation). Our claim narrowed to: does the break extend to the FX channel?
- **Regime literature standard is Markov-switching / MS-GARCH / HMM.** We use hand-set
  thresholds. Now disclosed openly in the README's Assumptions section; flagged as the biggest
  available upgrade (Phase 6b).

## README changes made
Added, against reproducibility-standard guidance:
1. **Abstract** at the top (was missing)
2. **Pipeline workflow diagram** in mermaid (was missing; GitHub renders it natively)
3. **Data access dates** column + explanation of why dynamic sources need them (was missing)
4. **Assumptions and Design Choices** section — 7 disclosed assumptions (was missing)
5. **How This Relates to Existing Research** — the FX→BTC vs BTC→FX positioning
6. **References** section with verified citations
7. Research Contributions expanded 4 → 5, each narrowed to a defensible claim
8. **Quickstart corrected**: it told users to `conda activate`, but the environment that
   actually works is the `.venv311` virtualenv. Both are now documented, and the silent
   CatBoost/MLflow degradation is disclosed.

All result values remain placeholders.

## Next
Phase 2 — research question, hypotheses, and literature note (`docs/literature.md`).
