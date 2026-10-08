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

## 2026-10-08 — Breakdown: an entry gate recovers about a fifth of the loss, and the volatility control does as well

The random-walk null could only lose its costs, so `gate_test.py` was extended with a scenario where a gate has something
to save: OU for 500 days, then reversion ends and the spread drifts (`breakdown_mild/breakdown/breakdown_hard`: ~2.5 / 5 /
10 s a year, same daily volatility). Thresholds are still pooled over the original four scenarios, so the gates have
never seen a breakdown. The earlier four-scenario cells reproduced exactly (deterministic seeds). Ungated PnL, % of
notional, before / after the break: +9.0 / -5.2, -12.9, -35.2 (a random walk after the midpoint: about 0).

Entry gates, change in PnL vs no gate (z), `kgrid`, 50% pass:

| gate | mild | base | hard | shut before the break | days to shut |
|---|---|---|---|---|---|
| rate, lower 20% | -1.2 (-0.9) | +2.2 (+1.5) | +5.7 (+1.9) | 18% | 57-82 |
| NSR(m*) | -1.1 (-0.6) | +2.0 (+1.2) | +2.3 (+1.3) | 42% | 12 |
| volatility (control) | -0.9 (-0.5) | +3.0 (+1.7) | +7.2 (+2.1) | 38% | 22-27 |

* **They recover 17-21% of the post-break loss** (rate gate: +2.7 of 12.9 base, +6.2 of 35.2 hard), and nothing at the mild
  drift. A rate gate pays only if more than 55% (base) or 32% (hard) of the candidate spreads break down.
* **Detection trade-off.** The posterior-rate gate is slow (it needs ~60-80 days of drifted data in a 252-day window) but
  quiet (it costs only 0.5% before the break); the volatility and NSR gates are fast but shut 38-42% of the time on
  healthy spreads (they cost ~2% before the break). The volatility control nets more than the rate gate and cuts drawdown
  more (-4.9 / -8.2 vs -1.8 / -5.3 points). The differences between gates are within noise (24 paths, z ~ 1.5-2), so the
  honest reading is "no evidence the posterior gate beats a matched volatility filter", not "it loses".
* **Why so little is saved.** After the break the strategy is in the market every day, so most of the loss is out of an
  entry gate's reach: the leg already open at the break accounts for 33% (base) / 28% (hard) of the post-break loss, and
  1-3 legs opened later (some before the gate notices) account for the rest.

## 2026-10-08 — Letting the gate close open legs is what pays, and the best gate is a scale-free kappa gate

`experiments/hjalmar/exit_test.py`. The gate may now CLOSE an open leg (`BertramRule(close=True)`). Four statistics, each
shut when its pooled-validation percentile is crossed ("pass share" = fraction of pooled windows it lets through; 0.9 shuts
the worst 10%): lower-20% net rate, lower-20% kappa (scale-free), NSR(m*), window volatility; plus a plain 3 s stop. Two
universes: every spread s = 2% (`results/20261008_exit_test`) and spread size ~ lognormal(sigma 0.5), run with
`SIZE_SIGMA=0.5` (`..._size0.5`). 24 fresh paths per scenario, paired z, `kgrid`.

Change in PnL vs no gate, % of notional (z), random sizes, pass share 0.9:

| gate | constant | kappa break | obs. noise | random walk | mild | base | hard |
|---|---|---|---|---|---|---|---|
| kappa, lower 20% | 0.0 | -0.6 (-2.0) | 0.0 | -2.7 (-1.6) | +4.5 (+2.7) | +12.8 (+3.5) | +33.8 (+5.3) |
| volatility | -3.0 (-1.6) | -1.3 (-1.5) | 0.0 | -2.6 (-1.0) | +5.2 (+1.6) | +12.6 (+2.9) | +33.8 (+4.6) |
| net rate, lower 20% | -0.7 (-1.5) | -1.9 (-3.3) | -0.3 (-1.0) | -0.9 (-1.6) | -0.3 (-0.6) | +2.6 (+1.9) | +12.3 (+4.9) |
| NSR(m*) | -1.4 (-1.6) | -2.0 (-2.8) | 0.0 | -2.3 (-1.7) | +0.1 (+0.1) | +1.7 (+1.9) | +1.9 (+2.1) |

* **Closing is what pays.** Entry-only gates recovered 17-21% of the post-break loss. With exits the kappa gate recovers
  48% / 65% / 77% of it (mild / base / hard; random sizes, ungated after-break loss 9.4 / 19.7 / 44.0), the rate gate at 0.7
  recovers 36% / 87% / 87% and the volatility gate at 0.9 62% / 90% / 82% (all-2% universe, loss 5.2 / 12.9 / 35.2). The loss
  before the break is untouched at these settings; what is lost is the ~60-80 days it takes to notice the drift.
* **Calibration matters more than the statistic.** At pass share 0.5 every gate costs 7-20% on healthy spreads; at 0.9 the
  kappa gate costs about nothing. The kappa gate's threshold in plain units is a half-life: at 0.9 it shuts a window
  only if the posterior cannot say, with 80% confidence, that the half-life is below **~392 days**. That shuts 0% of
  healthy-OU and noisy-OU windows, 4% of kappa-break windows (true half-life 60d) and 35% of random-walk windows.
  The whole range 0.8-0.95 (177-601 days) works: base +15.1 / +12.8 / +10.6, hard +37.8 / +33.8 / +31.4, with kappa-break
  costing -2.1 at 0.8 (it starts shutting half-life-60 spreads) and ~0 at 0.9+. Read as a rule: do not hold a spread you
  cannot credibly call mean-reverting within about a year.
* **The universe changes the controls.** With every spread at 2% the volatility gate had a free lunch (it knows the true
  scale): it cost -0.06 on healthy OU at 0.9 and beat the rate gate on breakdowns. With random sizes it costs -3.0
  (it shuts the big, healthy spreads) while the kappa gate costs 0.0; paired kappa-minus-volatility at 0.9: +3.0 (z +1.6)
  on constant OU, within noise elsewhere, so volatility detects a drift as well as kappa does but costs more on
  healthy spreads. The ABSOLUTE rate statistic is hurt by size (base +2.6 vs +12.8), so the statistic must be scale-free.
* **NSR(m*) is dominated at every setting**, as is the claim that uncertainty in the threshold is the object that matters.
* **The posterior's spread adds nothing over its mean.** Lower-20% rate vs posterior-mean rate (homogeneous run, all
  settings): paired differences -1.3 to +0.9, no pattern. Not ablated for the kappa statistic.
* **The plain stop does nothing** (-0.2 to -2.1; stop-outs 3-7% of legs). Its scale is 3x the estimated s, which inflates
  with the drift, and the trailing centre follows the drift, so the stop recedes as the spread runs. A loss-based stop with a
  cool-down is the real non-statistical baseline and is untested.
* **Break-even share of spreads that must break down for the kappa gate to pay (0.9): 1% (base, hard), 4% (mild)**;
  volatility 10% / 4% / 22%; rate 27% / 7% / never; NSR 39% / 37% / 89%.

Caveats, and they are large. (1) Simulation only, one breakdown design (a persistent drift from the midpoint, 2.5-10 s a
year, same daily volatility). (2) The pass share was chosen after seeing these test paths, so the headline numbers are
exploratory. The next step is leniency chosen on validation paths and one run on fresh seeds. (3) 24 paths per scenario; the
gap to the volatility gate is z about 1.6 on healthy cost. (4) Forced exits plus re-entry cost -2.7% on a random walk, which
hysteresis would reduce. (5) The false-entry rate is still not implemented; legs closed mid-way per path is the nearest
proxy (about 1.4-2.6 on breakdowns, about 0 on healthy spreads for the kappa gate at 0.9).

Consequence for the proposal: the hypothesis that survives is "condition the decision to HOLD a spread on the posterior of its
reversion speed kappa, with an observation-noise term, and close when it cannot be called mean-reverting". It should be stated
against a volatility gate matched on leniency, with spreads of different sizes, and it replaces the NSR(m*) gate.
