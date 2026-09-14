# Decisions

## Durable Project Decisions

- Use `SYSTEM_STATE.md` as the original single source of truth for historical project progress.
- Use `codex-memory/` as the Codex-facing memory layer for future chats.
- Keep research code under `src/` and notebooks as analysis frontends.
- Keep all modeling parameters in `config/settings.yaml`.
- Keep raw data append-only and write transformed data to processed/interim outputs.
- Use walk-forward validation and train-only fitting for scalers/PCA to avoid lookahead bias.
- Report results by regime where possible because regime dependence is central to the dissertation.

## Memory Workflow Decisions

- Every important folder/project gets its own `codex-memory/` folder.
- Every new task should start by reading the memory files.
- Any completed work should update `todo.md` and, if it changes project direction, `decisions.md`.
- Long-running sessions should add a short dated note under `logs/`.
