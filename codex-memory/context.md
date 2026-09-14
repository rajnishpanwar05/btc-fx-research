# Context

## Current Understanding

This project investigates whether exchange-rate movements across major, emerging-market, and commodity-linked currencies contain predictive information for Bitcoin returns, and whether that predictability changes across regimes.

The project is already implemented as a full research pipeline with data collection, cleaning, feature engineering, econometric models, machine learning models, deep learning models, statistical evaluation, notebooks, a Streamlit dashboard, and LaTeX paper assets.

## Core Research Question

Can Bitcoin price movements be predicted using FX exchange-rate signals, and is this predictability regime-dependent?

## Hypotheses

- H1: FX returns have no linear Granger-causal relationship with Bitcoin returns.
- H2: FX-Bitcoin predictability is stronger during emerging-market currency stress regimes.
- H3: On-chain Bitcoin metrics contain orthogonal predictive information to FX signals.

## Current Status

- Steps 1-8 are marked complete in `SYSTEM_STATE.md`.
- The full pipeline completed successfully on 2026-04-21.
- Remaining roadmap items are policy analysis plus paper/dashboard/pipeline finishing.

## Important Files

- `SYSTEM_STATE.md`: project state and roadmap.
- `PIPELINE_COMPLETE.md`: execution summary and key results.
- `README.md`: project overview and quickstart.
- `config/settings.yaml`: parameters.
- `config/assets.yaml`: asset universe and sources.
- `src/`: reusable source code.
- `notebooks/`: analysis notebooks.
- `results/tables/09_project_findings_summary.txt`: final findings summary.
- `results/tables/09_project_findings_table.csv`: final findings table.
- `paper/main.tex`: dissertation/paper draft.

## Useful Commands

```bash
make setup
make all
make dashboard
pytest
jupyter notebook notebooks/
```

## Working Rule

For future Codex sessions, read this folder first, then update `todo.md`, `decisions.md`, or `logs/` when project state changes.
