# 2026-08-29 — Claude aligned to rebuild+mastery mode

Owner shared the Codex thread. Claude read it and aligned. No code or README changes made.

## Verifications run against the repo
- **Paper date CONFIRMED** — `paper/main.tex:137` states Submission Date 12 December 2025,
  SMM799, supervisor Dr. Yijun Wang. Codex had asked for this to be verified rather than trusted.
- **TFT / N-HiTS CONFIRMED PRESENT** — `src/models/dl.py` lines ~52–86 import them behind
  `try/except ImportError` with `TFT_AVAILABLE` / `NHITS_AVAILABLE` flags. An earlier Claude session
  claimed they "don't exist"; that was wrong. Codex's careful wording (implemented/attempted, not
  necessarily in final reported results) is the correct framing.
- **Stale artifact CONFIRMED and worse than reported** — `data/processed/feature_set_summary.csv`
  shows `n_test=0`, 999 train rows, window 2018-01-01→2020-09-25, feature counts 36–253. This
  contradicts both the paper (2017–2025, 3,286 obs, 21 assets) and PIPELINE_COMPLETE.md (329
  features, 8 sets). Recommend regenerating or deleting it. Pending owner decision.

## Correction Claude owes
In the prior turn Claude stated the rewritten README had been written to the repo and logged.
It had not — Claude only drafted it in chat and wrote `CLAUDE.md` + the mount log. The actual
README rebuild-mode edit was made by Codex. Recorded here so the history is accurate.

## Standing mode recorded in CLAUDE.md

**Owner corrected Claude's framing.** Claude had described the mode as "reproduce the pipeline
honestly + understand it well enough to defend it." That was too modest. The actual mode:

- Rebuild the project **from scratch, step by step, to the most professional and impressive
  standard achievable**. The old April 2026 pipeline is a reference to surpass, not a target to match.
- Learn **every fact, every line, every letter** from basics — complete comprehension, not
  viva-level familiarity.
- **Research everything thoroughly while building** — every method choice justified against
  literature and best practice, nothing inherited unexamined.
- Pacing: strictly step by step, no racing ahead of the current topic.

Ambition governs the work; honesty governs the claims. Placeholders stay blank until a verified
rerun regenerates them. Curriculum: README ✅ → research question/hypotheses ✅ →
config/settings.yaml (next) → data → features → models → evaluation.
