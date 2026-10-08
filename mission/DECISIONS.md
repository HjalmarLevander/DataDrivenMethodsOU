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

## 2026-10-07 — Kalman and particle filter implemented; three findings

Both estimators work and pass the contract tests. Experiments in
`experiments/hjalmar/` (`flatness.py`, `confound.py`, `noise.py`).

**1. The entry threshold is robust; the rate is not.**
`m*` depends only on `s` and the cost. The rate surface around `m*` is flat: at
a realistic cost-to-volatility ratio (`chat = c/(sqrt2 s)` ~ 0.1, i.e. 30bp on a
2% spread) misestimating `s` by 1.5x costs ~1.6% of the rate, and by 2x costs
~5%. The loss scales roughly linearly in `chat`, so threshold precision only
starts to pay above `chat` ~ 0.5 — a round-trip cost above ~140bp on a 2%
spread. Cheap spreads cannot reward better threshold estimation, whatever
estimator produces it.

**2. Observation noise destroys kappa but barely touches s — and kappa is what
sets the rate.** With 50% observation noise, a plain AR(1) reports a 2.4-day
half-life against a truth of 20, while its estimate of `s` is only 5% off. Since
`m*` uses `s` alone, the entry barely moves (0.0125 -> 0.0129). But the rate is
linear in kappa, so expected round-trip time collapses from 96 days to 11 and
the expected rate is overstated **8.8x** (31.8x at 100% noise). The Kalman
filter cuts that to 1.4x and recovers the noise ratio D/s almost exactly, even
on 252-point windows — so D is identifiable.

Consequence: the uncertainty that matters is in **kappa, for deciding whether a
spread is worth trading at all and how to size it** — not in `s`, for deciding
where to enter. This reframes the proposal's hypothesis and should be reflected
in the next draft.

**3. The particle filter's advantage is specifically about tracking changes in s.**
First run showed the PF beating a 252-day rolling window on every scenario,
including `constant` — an information-set confound: the PF accumulates all
history, the window throws it away. Against an **expanding** window (matched
information set): `constant` 8.1% vs 8.3% (no advantage), `vol_jump` 9.2% vs
21.3% (halves the error). The `kappa_break` scenario holds `s` constant, so the
`m*` metric is blind to it by construction — fix the scenario or change the
metric before reading anything into that row.

Combined with finding 1: the PF genuinely tracks `s` better, but at realistic
costs that better tracking is worth well under 1% of the rate. It earns its
place through kappa and selection, if at all — not through the threshold.
