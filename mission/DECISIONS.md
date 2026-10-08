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

## 2026-10-08 — Engine and Bertram rule were wrong; fixed, and pinned by a test

Found while setting up the gate test, by running an **oracle** estimator (true kappa, s) through the engine.
Two defects, both from the 2026-10-06 structure commit:

1. The engine asked the rule for a decision *before* applying the order that fills today, so the rule saw a
   stale position and flickered in and out. Oracle run: 4,213 position changes against ~790 expected, 62% of
   holds <= 2 days. Now the rule is told the position it will hold once pending orders fill.
2. `BertramPointRule` exited at the mean, not at +m. Bertram's rule (and the proposal) reverse at +m. The
   docstring claimed they did.

After the fix: 605 changes, no hold under 2 days, median hold 45d (theory: one-leg time 48d). Realised
return = 1.85x `core.bertram.rate`. That is the expected ~2x: Bertram's formula is the long-only cycle
a->m->a; a two-sided band-switching strategy runs a profitable leg in each direction. `m*` is unchanged.
`tests/test_backtest.py::test_oracle_earns_the_theoretical_rate` now guards this.

**Void:** the 2026-10-06 smoke-run table (Bertram ~2x z-score; trade counts) came from the broken engine. The
estimation-level findings of 2026-10-07 (flat surface, noise biases kappa not s, PF edge) never touched the
engine and stand.

Also: three rule classes (point, posterior, volatility filter) became one `BertramRule(quantile, gate)`; a
gate vetoes *opening* a leg, never closing one. The `false_entry_rate` stub was wrong and untested; removed.
False-entry rate (a proposal metric) is therefore still **not implemented**.

## 2026-10-08 — Step 1: a noise-aware posterior, and the noise-free one is not just biased, it is never right

`models/kalman/grid.py`: exact grid posterior over (kappa, s, D), Kalman-filter likelihood vectorised over the
grid (0.05 s per 252-day fit). `kgrid0` is the same code with D pinned to 0. No sampler needed for 3 parameters;
the MH sampler is still worth building as the thing to validate against it. Grid now reaches 2000-day
half-lives (the old one stopped at 173d and could not say "random walk").

Coverage of the 90% interval over 100 windows per cell, 252 days (`results/20261008_calibration/`):

| | kappa, no-noise | kappa, noise-aware | rate, no-noise | rate, noise-aware |
|---|---|---|---|---|
| no obs. noise, half-life 10-40d | 0.89-0.92 | 0.89-0.93 | 0.89-0.98 | 0.90-0.97 |
| 50% / 100% obs. noise | **0.00** | 0.85-0.96 | **0.00** | 0.89-0.98 |
| half-life 80d | 0.84 | 0.81-0.92 | 0.84 | 0.84-0.98 |

* Wrong likelihood => confidently wrong. The noise-free posterior piles against the bottom of the grid
  (median fitted half-life 1.5-2d for a true 20d) and its interval never contains the truth.
* The noise term costs nothing when there is no noise (coverage unchanged), and recovers D/s (truth 0.5 -> 0.53-0.73;
  truth 1.0 -> 1.05-1.34, drifting high for slow spreads).
* The posterior median is far better than the EM point estimate at 100% noise (17d vs 7.9d for a true 20d).
* Prior matters for slow spreads: N(log 14d, 1.5^2) drops coverage to 0.64-0.77 at 80d. Default is flat in
  log kappa; `prior_sd` selects the informative one.

## 2026-10-08 — Step 2: gating new legs on the rate posterior separates spreads but does not pay

`experiments/hjalmar/gate_test.py`. `BertramRule` at m*(posterior-mean s); a gate vetoes opening a leg. Each gate's
threshold is a pooled quantile of its statistic over validation paths (12 per scenario, 4 scenarios, so the absolute
level counts), then every gate runs once on 24 fresh paths per scenario (1000 days, 252-day window, refit every 10,
cost 30bp). Control: the gate's own pass/fail series circularly shifted, which keeps the pass rate and persistence and
destroys the timing. Data: `results/20261008_gate_test/rows.csv`. Cells below: change in total PnL vs no gate, % of
notional (paired z), `kgrid`, gates pass 50% of pooled refit dates.

| gate | constant | kappa break | obs. noise | random walk |
|---|---|---|---|---|
| rate, lower 20% of net rate | -2.7 (-3.3) | -4.2 (-4.7) | -1.4 (-1.0) | -1.3 (-0.7) |
| NSR(m*), the proposal's gate | -7.6 (-6.1) | -4.8 (-5.3) | 0.0 | -2.6 (-1.5) |
| volatility (control) | -8.7 (-5.9) | -2.9 (-3.8) | -3.5 (-3.1) | -2.0 (-1.2) |

* **No gate beats trading ungated**, in any scenario. A lenient gate (70% pass) costs ~0 and gains ~0 (+0.6, z=+1.8
  under noise is the only positive cell of twelve). A strict one (30%) costs 7-11% on OU spreads.
* **The rate statistic is the best of the four.** It ranks true-OU windows above random-walk windows with AUC 0.92-0.94
  (NSR 0.81, volatility 0.83, and the volatility figure partly reflects my random walk wandering more than my OU). It
  blocks 21% of constant-OU windows against 43% for NSR and volatility, which is most of why it costs less. Only it
  has timing information: vs the same gate at the wrong time, +3.9 (z=+4.5) when kappa changes, +2.8 (z=+1.7) under
  noise, ~0 when nothing changes. NSR(m*) has none (-0.2, +1.3, 0.0, -1.8).
* **Why nothing pays: the random walk cannot lose more than its costs.** On a martingale a band-switching strategy
  earns minus the costs (ungated: +1.0% +/- 2.3%, 5.5 legs, ~1.7% expected cost drag), so that is the most any gate can
  save, and it is smaller than the path-to-path noise. The same gate gives up 2-4% on OU spreads it blocks falsely. A gate
  pays only against spreads that lose MORE than costs, i.e. ones that trend or break down, which is exactly where false
  entries and stop-outs live. **The scenario set has no such case; adding one (OU, then a drifting random walk) is the
  next experiment.** Until then "never pays" is conditional on the scenarios.
* **Drawdown falls with gating** (random walk 14.3 -> 8.2, obs. noise 14.3 -> 12.5 for the rate gate), but against the
  wrong-time control the timing does not help (+0.1, +1.0, -0.9, +2.0), so the reduction is "trade less", not "trade
  better". The proposal's drawdown claim has support only in that weak sense.
* **Estimators.** Under noise the noise-blind posteriors (`mle`, `kgrid0`) pass the noisy spread 100% of the time, because
  their inflated rate always clears the threshold; only `kgrid` treats it like the clean OU of the same latent half-life.
  Cross-estimator PnL at a fixed pass fraction is confounded by the pooled thresholds, so read the pass rates, not the PnL.

Caveats. 24 paths per scenario and ~100 cells: only |z| >> 2 is evidence. The observation-noise baseline whipsaws (45
legs vs 14 in the clean case) because the band comes from the latent s but is applied to the noisy observation; trading the
Kalman-filtered state (Elliott) is untested and likely fixes it. False-entry rate is still not implemented.

Consequence for the proposal: the hypothesis should say the gate conditions on the posterior of the NET RATE (kappa), not on
NSR(m*), and the claim to test is detection of a breaking spread, not saving cost on a stationary one.

## 2026-10-08 — The centre is the largest estimation error, and the proposal leaves it out

The proposal centres the spread on a trailing mean and says uncertainty in the centre is not modelled. At a 252-day window
the sd of that mean is 0.32 / 0.44 / 0.59 / 0.73 s for half-lives of 10 / 20 / 40 / 80 days, i.e. 0.5-1.2x the band m*
(0.62 s at 30bp). An oracle that knows kappa and s exactly earns 0.80 of the theoretical rate at a 252-day centre window
and 0.93 at 4000 days, so centre error costs ~13% of the return, about 8x what a typical 1.5x error in s costs (1.6%).
Not tested against any fix (longer centre window, a Kalman level, a seasonal anchor).
