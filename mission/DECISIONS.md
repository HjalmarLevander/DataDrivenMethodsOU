# Decisions log

Append-only. Every specification tried, including the ones that failed, with a
date and a reason. This is what lets the write-up say honestly how many things
were tried — the alternative is accidental specification search.

Format: `## YYYY-MM-DD — short title` then what was decided, why, and what it
rules out.

---

## 2026-10-06 — Repository structure

Separated by concern: `mission/`, `simulate/`, `models/`, `rules/`, `backtest/`,
`data/`, `validate/`, `results/`, `experiments/`. One owner per `models/`
sub-folder so parallel work does not collide.

Ported from earlier scratch work, as validated maths rather than findings: the
OU/Bertram core, the exact grid posterior, the AR(1) plug-in with and without
bias correction.

Earlier exploratory *results* were deliberately **not** carried over — those runs
were brief and not held to this repo's standards. They survive only as
hypotheses and traps in `DIRECTIONS.md`.

## 2026-10-06 — Parameterise by (kappa, s), not (kappa, sigma)

`m*` depends on `(kappa, sigma)` only through `s = sigma/sqrt(2 kappa)`.
Parameterising by `(kappa, s)` makes threshold uncertainty and timing
uncertainty separately visible. Rules out any result that silently mixes them.

## 2026-10-06 — Measured: the reversion check is low-powered

On a 252-day window, `validate.reverts_more_than_null` detects true half-lives
to about 8 days, sits at the ~10th percentile at 15 days and the ~27th at 30
days. The spreads of interest are 20–40 days, so the check is blind in exactly
the range that matters.

Consequence: a failed check is **not** evidence against mean reversion. Recorded
in `tests/test_validate.py` so it cannot be quietly forgotten.
