# Literature Note

> Phase 2 of `REBUILD_PLAN.md`. Written 2026-09-05.
> Purpose: establish what is already known, so the project claims only what is genuinely
> its own — and so a weak or null result can be interpreted rather than apologised for.
>
> **Sourcing rule:** every citation below has had its authorship verified independently of
> its title. Where a paper was read only via abstract or summary rather than in full, that
> is stated.

---

## 1. Which direction does the information flow?

**Feng, W. & Zhang, Z. (2023). "Currency exchange rate predictability: The new power of
Bitcoin prices." *Journal of International Money and Finance*, 132.**
*(Read: abstract and summaries. Full text paywalled — obtain via university library in Phase 8.)*

They build a forward-looking pricing model in which **exchange rates are a fundamental of
Bitcoin**, and then test whether Bitcoin prices predict nominal exchange rates. They find
predictability both in-sample and out-of-sample, and report Granger causality running from
Bitcoin returns to exchange rates.

**Why this matters to us.** Their theory motivates our direction; their empirics test the
other one. This project asks whether the relationship runs **FX → Bitcoin**, which their
framework implies should exist but which they do not examine. This is our clearest point of
differentiation, and it must be stated explicitly so the project is never read as a
replication.

**Corroborating evidence on our side of the question.** Industry research (S&P Global) reports
**no Granger causality from the dollar index to Bitcoin**, with a daily return correlation of
roughly −0.16, interpreting the co-movement as both assets responding to common liquidity
conditions rather than one forecasting the other.
*(Read: secondary summary only. Locate and verify the primary S&P publication before citing
it in the paper.)*

> **Implication for H1:** a null result would be *consistent with existing evidence*, not an
> anomaly. Our contribution is to test it across a broad currency cross-section including
> emerging markets, under a rigorous forecasting protocol, and conditional on regime.

---

## 2. The emerging-market capital-flight channel — and its aggregation problem

This is the most important section of this note, because it both **supports** H2's mechanism
and **constrains** what H2 can honestly claim.

**Di Casola, P., Habib, M. M. & Tercero-Lucas, D. (2022). "Global and local drivers of Bitcoin
trading vis-à-vis fiat currencies." ECB Working Paper No. 2868.**
*(Read: title page, abstract, and non-technical summary in full.)*

- **Data:** Bitcoin trading volumes on peer-to-peer exchanges (LocalBitcoins, Paxful) against
  **44 fiat currencies** — 14 advanced economies excluding the US dollar, plus 30 EMDEs.
  **Weekly, January 2018 – April 2022.**
- **Findings:** Bitcoin trading is largely driven by speculative motives, with evidence of a
  global crypto cycle; momentum, past Bitcoin volatility, and global financial volatility all
  matter. Critically, **depreciation of an EMDE's domestic currency induces more Bitcoin
  trading — explicitly *not* the case for advanced-economy currencies** — an effect
  strengthening after COVID-19. Banking depth and digitalisation are negatively correlated
  with a currency's loading on the global factor.

**Graf von Luckner, C. M., Koepke, R. & Sgherri, S. (2024). "Crypto as a Marketplace for
Capital Flight." IMF Working Paper 2024/133.**
*(Read: abstract and summary.)*

Crypto markets match agents who lack legal FX access with agents who have it, producing
**persistent crypto price premia in local relative to global markets** where capital controls
bind. The authors are careful: crypto is a marketplace for capital flight **that has already
occurred**, rather than a novel channel creating it. They propose local crypto premia as
indicators of excess FX demand.

### The aggregation problem — read this before designing H2

Both papers support the economic mechanism behind the EM Capital Flight Index. But note what
each one actually measures:

| | ECB WP 2868 | IMF WP 2024/133 | **This project** |
|---|---|---|---|
| Outcome measured | P2P **trading volume** | **Local price premia** | **Global BTC-USD returns and volatility** |
| Level | Country-local | Country-local | Global market |
| Frequency | Weekly | Case studies | Daily |
| Period | 2018 – Apr 2022 | to 2024 | [DATE RANGE], includes post-ETF |

The documented channel operates on **local volumes and local premia**. This project forecasts
the **globally priced BTC-USD return**. The mechanism can therefore be entirely real and still
fail to produce global return predictability, because local capital-flight demand may be too
small relative to global Bitcoin turnover to move the world price.

> **This gives the project a principled, pre-registered reason to expect weak FX → BTC return
> predictability.** That converts a null finding from a disappointment into a substantive
> result: *the micro-channel documented by the ECB and IMF does not aggregate into
> macro-level price predictability.* This may be the strongest available framing of the
> project's contribution, and it should be stated as an expectation **before** results are
> seen, not retrofitted afterwards.

Two honest caveats to carry forward: neither paper measures returns, and the ECB sample ends
in April 2022 — entirely before the ETF era this project treats as a distinct regime.

---

## 3. Is Bitcoin a risk asset or a safe haven? The evidence is contested

*(Read: search summaries across several papers. Individual papers to be verified before
citation in the paper itself.)*

The literature does not agree, and the disagreement is itself informative:

- **Against safe-haven status:** Bitcoin responds *negatively* to VIX increases, behaving like
  a risky asset, while gold and the dollar respond positively. One reported estimate: a
  one-standard-deviation VIX increase is followed by a decline in Bitcoin prices over the
  following three months.
- **For hedging properties:** other work finds Bitcoin hedges US dollar pairs and reacts
  positively to uncertainty at higher quantiles and shorter horizons.
- **The reconciliation:** several studies conclude Bitcoin's association with systemic risk is
  **episodic, time-varying, and restricted to specific regimes.**

> **Implication for H2.** The contradictions in this literature are most plausibly explained by
> *regime dependence* — studies covering different periods reach different conclusions because
> the relationship genuinely changes. This is direct justification for the project's central
> design choice, and it should be used as such: regime-conditional evaluation is not a
> refinement here, it is the correct specification.

---

## 4. The ETF structural break is already documented

*(Read: search summaries. Verify primary sources before citing.)*

Post-approval research reports a sharp change in Bitcoin's behaviour after 10 January 2024:
conventional factor models explained little of Bitcoin's variation before approval (adjusted
R² ≈ 0.11) and substantially more afterwards (≈ 0.30 for a four-factor specification), along
with "structural decoupling" from altcoins and ETF-driven liquidity segmentation. Spot ETFs
absorbed a large share of circulating supply within eighteen months.

> **Implication for Contribution 3.** We cannot claim to discover the break. The defensible
> question is narrower and untested: **does the break extend to the FX transmission channel
> specifically?** Prior work documents changes in factor exposure and in crypto-internal
> correlations, not in the FX relationship.

---

## 5. Regime methodology — where this project currently falls short

The Bitcoin regime literature predominantly **estimates** regimes from the data: Markov-switching
models, MS-GARCH, hidden Markov models, hidden Markov copulas, and change-point methods are all
standard.

This project currently **imposes** regimes: a VIX threshold, an EM stress percentile, a calendar
dummy at the ETF date. That is transparent and interpretable, but it embeds the researcher's
judgement about when a regime starts, and it produces small, arbitrary subsamples.

Note that `config/settings.yaml` already contains `ms_var_states: 2` and `dcc_garch_lags: 1` —
the original design intended estimated regimes and never implemented them.

> **This is the single largest methodological upgrade available (Phase 6b).** Implementing
> Markov-switching regimes would align the project with field standard, close the gap between
> configuration and code, replace arbitrary thresholds with estimated states, and give H2 a
> properly powered test.

---

## 6. Where this project sits

Four gaps, in descending order of defensibility:

1. **Direction.** FX → Bitcoin is under-tested relative to Bitcoin → FX.
2. **Aggregation.** Whether the documented local EM capital-flight channel shows up in globally
   priced Bitcoin returns has not, to our knowledge, been tested directly.
3. **The ETF break in the FX channel specifically**, as opposed to in factor exposures or
   crypto-internal correlations.
4. **A like-for-like model comparison** — econometric, ML, and deep learning under one
   walk-forward protocol with formal forecast-comparison tests, rather than one family
   evaluated in isolation.

---

## 7. Hypotheses, sharpened

Revised against the literature above. Changes from the previous wording are noted.

### H1 — Incremental FX information
> FX returns provide no predictive information for Bitcoin returns or volatility beyond that
> contained in Bitcoin's own return and volatility history.

*Unchanged in substance.* Now explicitly positioned against Feng & Zhang's opposite-direction
finding and the reported absence of DXY → Bitcoin Granger causality. **Prior expectation: we do
not expect to reject H1 broadly.** Stating this in advance is what makes a null result a
finding rather than an excuse.

### H2 — Regime dependence
> Any FX-Bitcoin predictive relationship is not constant across market states. It is expected
> to be strongest during emerging-market currency stress, consistent with the capital-flight
> channel documented at the local level by the ECB and IMF.

*Sharpened.* Now carries an explicit directional prediction (EM stress, not merely "some
regimes") and an explicit theoretical source. It also carries the aggregation caveat: because
the documented channel operates on local volumes and premia rather than global prices, the
effect on globally priced returns may be small even if the mechanism is real.

**A note on testing H2 well.** The ECB finding is an asymmetry — EM currencies matter,
advanced-economy currencies do not. That asymmetry is directly testable here by comparing the
marginal contribution of the EM currency block against the advanced-economy block. That test is
sharper than a regime split alone, and it is a genuine prediction the literature makes about
our data.

### H3 — Incremental on-chain information
> Bitcoin's on-chain metrics provide predictive information beyond that contained in FX and
> macro-financial signals.

*Sharpened.* The ECB paper finds Bitcoin trading is driven substantially by speculative and
crypto-internal dynamics — momentum, past Bitcoin volatility, a global crypto cycle. That
predicts on-chain and crypto-internal variables should carry **more** weight than external
FX signals, which is a testable ordering rather than a vague expectation.

---

## 8. How to read each possible outcome

Agreed in advance, so results cannot be reinterpreted opportunistically after the fact.

| Outcome | Interpretation |
|---|---|
| H1 not rejected (no FX → BTC predictability) | Consistent with prior evidence and with the aggregation argument; the local capital-flight channel does not reach global prices |
| H1 rejected broadly | Notable and contrary to prior evidence; requires careful robustness work before being claimed |
| H2 supported (EM stress regime stronger) | Supports aggregation of the ECB/IMF channel; the strongest positive result available to this project |
| H2 not supported | The channel remains local; strengthens the aggregation argument |
| EM block outperforms AE block | Direct confirmation of the ECB asymmetry in a new outcome variable |
| H3 supported | Consistent with the ECB's crypto-cycle finding; Bitcoin is driven more by its own dynamics than by external FX |

---

## References

- Di Casola, P., Habib, M. M. & Tercero-Lucas, D. (2022). *Global and local drivers of Bitcoin
  trading vis-à-vis fiat currencies.* ECB Working Paper Series No. 2868.
- Feng, W. & Zhang, Z. (2023). Currency exchange rate predictability: The new power of Bitcoin
  prices. *Journal of International Money and Finance*, 132.
- Graf von Luckner, C. M., Koepke, R. & Sgherri, S. (2024). *Crypto as a Marketplace for
  Capital Flight.* IMF Working Paper WP/24/133.
- Diebold, F. X. & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business &
  Economic Statistics*, 13(3).
- Hansen, P. R., Lunde, A. & Nason, J. M. (2011). The Model Confidence Set. *Econometrica*, 79(2).
- Harvey, D., Leybourne, S. & Newbold, P. (1997). Testing the equality of prediction mean
  squared errors. *International Journal of Forecasting*, 13(2).

### To obtain and read in full before submission
- Feng & Zhang (2023) — full text via university library
- The primary S&P Global publication on DXY → Bitcoin Granger causality
- Primary sources for the post-ETF factor-structure results
- At least two MS-GARCH / Markov-switching Bitcoin papers, ahead of Phase 6b
