# Decisions log

Append-only. Every specification tried, including the ones that failed, with a
date and a reason. This is what lets the write-up say honestly how many things
were tried — the alternative is accidental specification search.

Format: `## YYYY-MM-DD — short title` then what was decided, why, and what it
rules out.

Scripts and tables cited below that are not in the repository (research scripts beyond `scripts/01-06`, and
`results/extension/tables/` other than tables A and B) were exploratory and are kept out of the submission.

---

## 2026-10-06 — Repository structure

Separated by concern: `report/research_log/`, `simulate/`, `models/`, `rules/`, `backtest/`,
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

## 2026-10-12 — Translation (shape) map: the mechanics work, the map adds about nothing

`experiments/hjalmar/translation_{toy,fit,predict}.py`. Idea: map a spread onto a unit OU with a monotone state map, X = h(Y)
(a translation process; in discrete time a Gaussian-copula AR(1)), fit kappa on the mapped path, set Bertram's bands in mapped
space and map back. Truth: a transformed OU, so the map's family contains it (the favourable case); half-life 20d, 252d windows.

* Mechanics: with h fitted on a 2000-day history the round trip is exact and the mapped path passes OU diagnostics; the
  heteroskedasticity that skew causes in plain OU disappears (corr(resid^2, y^2) 0.33 -> 0.03). An h fitted on the window's own
  ranks is worse than no map: it injects het 0.21 into a pure OU and makes a random walk look like a 14d half-life (a hold-out
  KS of 0.57 against ~0.2 for OU catches it).
* Value, against plain OU given the SAME long-history centre and scale: regret (rate / oracle rate) changes by -0.013 / +0.013 /
  +0.078 (no / mild / strong skew) with a 5000-day shape history and -0.025 / -0.013 / -0.003 with 2000 days; forecast RMSE
  within +-1%. The first run credited the map with ~+10%. That was the long-history centre and scale, worth 7-13% of the rate
  (4% of 20-day forecast RMSE) to plain OU as well, and only visible after adding the matched control.
* Observation noise is not fixed by any map (kappa 8-11x too high, k5/k1 0.32).

Consequence: do not add the map. The long-history centre/scale is the part worth keeping (cf. the 2026-10-08 centre entry).

## 2026-10-12 — Real data: fixed-contract futures spreads show no tradable mean reversion (2010-2017)

First use of real data: `~/futspread_data`, the same Datastream contract tables the proposal names. DEVELOPMENT YEARS ONLY:
signals 2010-2017, earlier years used only as history; 2018-2020 and 2021-2025 untouched. Scripts
`experiments/hjalmar/{spread_data,reversion,posterior_test,real_backtest,shape_check,design_check}.py`; outputs
`results/20261012_{reversion,posterior,real_backtest,shape_design}/`.

Why first: a fixed-delivery-month spread is a difference of forward prices, so no-arbitrage makes it close to a martingale under
the pricing measure. Mean reversion of the SPOT refining margin is already in the curve. Bertram's edge is E[change | deviation],
so measure that directly before improving any estimator.

Test: held contract = nearest delivery month with >= 30 business days to the earlier leg's expiry. b_h = slope of the next-h-day
change inside that contract (fill at t+1) on the deviation from a centre, both in units of the 252d sd. Null: every day's
increment sign-flipped (one coin per date, shared by all contracts): same volatility, term structure and clustering, no
predictability. Power: the same pipeline on OU paths. Spreads: the six listed in data/pull.py before testing. Centres, fixed before
running: trailing 252d (the proposal), 3-year held level, seasonal (same delivery month, same days to expiry, prior 3 years),
curve (the contract 12 months later on the same day).

* Trailing centre: no reversion in any spread; z from -0.70 to +2.0 over 24 cells (h = 1, 5, 10, 20). A 20d-half-life OU gives
  z ~ -5. The edge the 252d OU fit itself promises is rejected by 3.5-5 null sd (gasoline, distillate; h = 5-20). The fitted
  half-lives (median 10-57d; cracks 35 and 40d) are what a demeaned random walk gives (~39d, PLAN.md).
* Other centres: the only z below -2 among 96 cells is -2.2 (gasoline, 3-year level). Many are strongly POSITIVE (Brent-WTI vs
  3-year/curve +3.9 to +7.1, crush +4.4 to +9.3, curve centre +2.5 to +3.7 for distillate and CL calendar): deviations continue
  rather than revert, consistent with regime shifts and with the carry premium (backwardated contracts tend to appreciate).
* Longer horizons (h = 20/40/60, buffer 70): gasoline z +0.1 to +0.3, distillate +1.9 to +2.2.
* Posterior confidence (exact grid, flat priors; centre fixed vs integrated out under N(window mean, (2 sd)^2)): top-minus-bottom
  tercile reversion slope for P(hl<60), kappa_q20, kappa_mean, -U (NSR) and -vol: no |z| above 2.5 in 80 cells, no consistent
  sign; NSR leans the wrong way for distillate (z +2.5, joint, h = 5). The posterior mean does as well as the uncertainty-aware
  statistics.
* Calibration against the martingale: share of windows with P(hl<60) > 0.9 on sign-flipped data, fixed centre 9.5% / 8.2%, joint
  centre 3.1% / 2.6% (gasoline / distillate); on the data, fixed 18% / 10%, joint 7% / 2.7%. Integrating out the centre cuts false
  confidence to about a third.
* Backtest (held contract, P&L within contract, rolls charged, c = $0.05/bbl): net Sharpe -0.39 to +0.04 for z=2, Bertram MLE,
  Bertram posterior, posterior q=0.9 (the proposal's p_t), NSR gate (its U_t) and kappa gate with exits; gross -0.34 to +0.10.
  The SE of an 8-year Sharpe is ~0.35, so all are zero. Max drawdown $28-65/bbl. Gate cut-offs were in-sample (in their favour).
* Shape: skew and excess kurtosis of the standardised deviation sit inside the martingale surrogate's 90% band (2 borderline cells
  of 24); the 2010-13 and 2014-17 halves differ no more than a martingale's do. Nothing for a shape map to fix.
* Design, with the fitted parameters and daily sampling: chat = c/(sqrt2 s) ~ 0.01, so m* ~ 0.3 s and threshold precision is
  worthless (cf. 2026-10-07). Bertram legs (-m to +m) take 34-75 trading days for half-lives 20-60d, 1.4-1.5x the continuous-time
  formula at such narrow bands, and only 34-51% finish inside the proposal's 20-session holding limit.
* Data: HO switched to the ULSD specification with the May 2013 contract; those contracts start with < 252 days of history
  (55 dates in Feb-Apr 2013 are ineligible).

Caveats: development years only, 8 years; 60d reversion is only borderline-detectable with the trailing centre; costs are
assumptions; the posterior is the exact grid with a conditional likelihood (an MCMC run would sample the same posterior); 96 + 80
cells, so single |z| ~ 2 are expected by chance.

Consequence: on these instruments no estimator (MCMC, particle filter, shape map) can create the edge Bertram assumes, because the
conditional expectation it trades is about zero. What survives: H1 (calibration), and the posterior as a tradability screen,
where integrating out the centre makes it far harder to fool. The 20-session holding limit should go, or be at least ~3x the
expected leg. Bertram's machinery (cost-aware threshold and its uncertainty) can only pay where reversion is real AND chat is
large: arbitrage-bounded spreads (ETF vs NAV or constituents, cash-futures basis) or equity residuals (short-term reversal),
not spreads of forward prices.

## 2026-10-12 — The reversion on a crack chart is mostly the roll, i.e. seasonal pricing

`experiments/hjalmar/chart_vs_tradable.py`, output `results/20261012_shape_design/chart_vs_tradable.txt`. Same data and years.
The front-month chart's daily change splits exactly into the change inside yesterday's contract (earnable) plus the jump to the
next contract on a roll day (not earnable). Signal: how stretched the CHART is versus its own 252d mean.

* Gasoline: the chart does mean-revert. Slope -0.15 (h=20) and -0.65 (h=60), z -2.5 and -2.9 against flipped tradable
  increments. Of the h=60 slope, -0.49 is roll jumps and -0.17 (z -1.0, not significant) is earnable. The jumps are seasonal
  pricing: April-September (summer-grade RBOB) contracts averaged $20-24/bbl against $13-15 for winter months, 12 rolls a year,
  mean |jump| $1.91/bbl. The seasonal swing is in each contract's price all along, so a holder cannot earn it.
* Distillate: the chart did not revert in 2010-2017 (z +0.4 to +1.0); seasonality is weaker (winter months ~$4/bbl higher).

Consequence: the "visible" crack reversion is real but sits mainly in contract switches (and in the spot margin, which is not in
this data). This is the roll artifact data/pull.py warns about. A slow earnable component in gasoline at ~60 days cannot be ruled
out with 8 years, but it is about a quarter of what the chart suggests.

Seasonal check (`results/20261012_shape_design/seasonal_drift.txt`): earnable within-contract change summed per calendar month,
2010-2017 against 2006-2009 (pre-sample history, outside the split). Months that look significant in one period flip sign in the
other: gasoline Jul +2.6 $/bbl (t 2.5) vs -0.9, Feb +2.9 (t 2.0) vs -0.7, May +0.5 vs +3.8 (t 6.3); distillate Aug +2.5 (t 2.9)
vs -0.9, Jul +1.4 vs -2.3 (t -2.3). No stable seasonal drift. 24 months x 2 periods, so a few |t| > 2 are expected by chance.

## 2026-10-15 — Built the submitted proposal; first development run and calibration study

Branch `build-proposal`. Implemented exactly as written in the submitted proposal (ProjectProposal_DataDriven.pdf):
`data/pull.py` (fixed pairs, earliest LTD/FND deadline -- FND is never before LTD for CL/RB/HO, checked -- session gaps,
eligibility, frozen prior constants: gasoline mu_dev 14.44, s_dev 2.26; distillate 22.20, 2.92), `models/mcmc/metropolis.py`
(MH on (log h, log s, mu) with the stated priors, 4 chains, rank-normalised split R-hat and bulk/tail ESS, extend once then
abstain; matches independent 3-D quadrature in tests/test_mcmc.py), `backtest/proposal.py` (Steps 3-4, common MLE exits, matched
replay), CLI `proposal --period dev|val|test` (test refuses without --unlock-test) and `calibrate`. Default chain length 2000
warm-up + 5000 draws: shorter chains missed R-hat < 1.01 on ~40% of 252-day windows.

Development run, 2010-2017, c = $0.05 (`results/20261015_230722_proposal_dev`):
* Sharpe: gasoline z2 -0.54, MLE -0.52, plug-in -0.40; distillate z2 -0.51, MLE +0.20, plug-in +0.03 (SE ~0.35). Same signs at
  every cost.
* MLE exits: timeout 52-59%, profit 31%, stop 10-17%. The 20-session cap ends most trades before the far-side target.
* The filter grid trades 1-20 times per spread in 8 years; none approaches the 30 validation trades across both spreads that
  selection requires in 3 years, so the proposal's own fallback, (0.90, 0.50) with "insufficient validation evidence", is the
  likely outcome. At the baseline's entries the median direction probability p is ~0.5 and U ~0.4.
* Matched replay (baseline trades the gate accepts vs depth-matched random subsets): gasoline p>=0.8: 6 of 110 accepted, +0.88 vs
  -0.70 (88th percentile); distillate p>=0.5: 38 of 101, +0.72 vs +0.15 (93rd); distillate p>=0.8: 2 accepted, worse. No evidence.
* Plug-in: median holding 1-4 sessions with 68-72% "profit" exits. Its entries use the posterior-median centre while the common
  exits use the MLE centre, so a plug-in entry can already sit past the MLE profit target and exit the next session. A design
  decision for the group (exclude such entries, as stops are excluded, or give the plug-in its own exits), not changed here.

Calibration (`results/20261015_230850_calibration`, 500 paths per design):
* Joint posterior, 90% intervals: kappa, s and m* cover 0.83-0.99 (under at half-life 20, over for slow/short windows); mu and the
  boundaries mu +- m* cover 0.91-1.00 (conservative).
* Fixed centre: kappa, s, m* cover 0.88-0.97, but the boundaries only 0.12-0.36 because centre error is ignored. Integrating out
  the centre is what makes the entry boundaries honest -- the proposal's main methodological claim holds in simulation.
* Point accuracy: the joint posterior-median m* is worse than fixed or MLE (|error| 0.28-0.39 vs 0.13-0.14 at half-life 20, 252
  days): its long half-life tail inflates s.
* Sampler: 0-28% of windows fail the convergence bar (worst at 126 days, half-life 5).
* At a window's last session the baseline enters 69-85% of the time on OU and 80% on a random walk (it cannot tell them apart);
  the filter accepts 0% on the random walk but also 0-11% on OU with half-life 20-60, and 39-64% only at half-life 5 with
  252-504 days. Safe against spurious entries, nearly powerless at the half-lives that matter.

## 2026-10-16 — Error analysis: kappa*T drives the error; the joint posterior overshoots; volatility mismatch drives real losses

Full write-up: `report/research_log/ERROR_ANALYSIS.md`. Scripts `experiments/hjalmar/error_{sim,sim_report,trades,real_variants}.py`,
outputs `results/20261016_error/`. Development data only. Specifications tried (none adopted; decisions for the group):
* Simulation, 9 designs x 200 paths: log error of s on log error of kappa has slope -0.49 for every estimator, while the daily
  volatility is known to +-5%: threshold error is half the kappa error. MLE kappa bias +0.04 to +1.33 (log) as kappa*T falls 70 -> 1.5.
* The proposal's joint posterior (conditional likelihood, mu ~ N(mu_dev, (5 s_dev)^2)) is biased the other way: median kappa
  understated 3-5x at kappa*T 3-9; m* +46% to +70%; posterior sd(mu) 2.7-3.3 s against an actual centre error of 0.5-0.7 s; 12-28%
  non-convergence. Cause: as kappa -> 0 the conditional likelihood stops identifying mu and the wide mu prior gives slow reversion
  weight (Schotman & van Dijk 1991).
* Variants at half-life 20 / 60, window 252: exact likelihood (first observation's stationary density) |m* error| 0.20 / 0.25,
  converged 98%, m* coverage 0.90 / 0.95; mu prior 2 s_dev 0.26 / 0.34, 98%; 10 s_dev 0.71 / 0.80, 66-79%. All keep upper-boundary
  coverage 0.97-1.00; the fixed centre gives 0.12-0.26.
* Gate: U ~ 0.7 x (1/2) sd(log kappa); U <= 0.25 needs kappa*T >~ 35. On real entries p ~ 0.5 because posterior sd(mu) = 3.3 s0.
  Re-run with the exact likelihood or a 2 s_dev prior: the gate passes 37-45 of 211 entries at p >= 0.8 (against 8), but accepted
  trades averaged -$0.53 / -$0.65 against -$0.04 / +$0.01 for rejected (~1 SE). No support for H2.
* Real trades (211, c = $0.05): model-predicted gain +$0.65 against realised -$0.13 (corr -0.07). The only significant explanatory
  variable is daily volatility during the trade / in the window (rho -0.21, p < 0.01): median 1.27, stops 25% vs 6% across its
  terciles, worse for entries 25-40 sessions before the deadline (1.35x, -$0.32/trade) than 40-60 (1.16x, +$0.45). Futures maturity
  effect: the window is mostly the contract's quiet deferred life.
* Plug-in benchmark: 48% of its entries start past the MLE profit target and exit next session.

## 2026-10-21 — PRE-REGISTRATION: signal screen (written before any of these tests were run)

Question: does any of these signals predict the TRADABLE change of the held crack contract (inside the contract, fill at t+1)?
Development years 2010-2017 only; gasoline and distillate cracks (the proposal's instruments).
Test (as reversion.py): Y_h = (L[t+1+h] - L[t+1]) / sd_252, h in {1, 5, 10, 20}; X = the signal; b_h = OLS slope of Y on X.
Null: daily increments sign-flipped (one coin per date, shared by all contracts), price-derived signals recomputed on every
surrogate, external (EIA) signals held fixed; 300 surrogates; z = (b - null mean) / null sd.
Signals (6):
  S1 wavelet       causal soft-threshold denoising: on the held contract's trailing 252 settlements, db4, 4 levels, universal
                   threshold sigma*sqrt(2 ln n), sigma = median|finest details| / 0.6745, soft; X = (denoised LAST value - window
                   mean) / window sd. Reversion predicts b < 0; it must also beat the raw deviation (known ~0).
  S2 near carry    X = (F_M - F_{M+1}) / sd, front minus next delivery month on the same day. Carry predicts b > 0.
  S3 far curve     X = (F_M - F_{M+12}) / sd. Already tested as a centre on 2026-10-12 (z +0.2 to +3.7): a confirmation, not a discovery.
  S4 inventory     EIA weekly stocks (gasoline for G, distillate for D; WGTSTUS1, WDISTUS1) minus the mean of the same week in the
                   previous 5 years, / trailing 156-week sd; used from the Thursday after the week-ending Friday (the report is
                   normally Wednesday, so this is conservative). Fundamentals predict b < 0; efficient markets predict 0.
  S5 inv. surprise weekly change in stocks minus the mean change of that week in the previous 5 years, same scaling and timing.
  S6 vol regime    interaction: trailing-centre reversion slope in the top minus bottom tercile of (20-day realised vol / 252-day
                   window vol). A conditioning test, not a direction signal.
Diagnostic, not a signal: is there observation noise for denoising to remove? Lag-1 autocorrelation of daily within-contract
changes, and the noise-aware posterior's D/s on sampled windows.
Multiple testing: 6 x 2 spreads x 4 horizons = 48 cells. A cell counts only if |z| >= 3.3 (two-sided Bonferroni 5% over 48). A
signal counts only if it also keeps its sign at every horizon, in both spreads and in both halves (2010-13, 2014-17). Anything
weaker is reported as "no evidence". Survivors only: a simple sign rule net of $0.05 as an economic check.

## 2026-10-21 — Signal screen result, and one confirmatory test pre-registered

Screen (`experiments/hjalmar/signals.py`, `results/20261021_signals/`): NO signal passes the pre-registered rule.
* Noise diagnostic: there is no observation noise to remove. Lag-1 autocorrelation of daily changes -0.009 / -0.002 (z -0.2 / -0.1);
  noise-aware posterior D/s 0.06 on real windows = 0.06 on noise-free simulated OU (0.63 with 50% noise). Hence S1 wavelet = the raw
  deviation (correlation 0.991) and inherits its null result (z -0.6 to +1.7).
* S2 near carry: distillate z +8.6 to +13.6, gasoline -1.4 to -2.3 (fails the sign rule). Follow-up: the distillate effect is one
  episode, early 2011 (WTI glut, product cracks trending up); without 2011 the slope falls from +0.25 to +0.04 (h=5) and +0.74 to
  +0.16 (h=20); positive in 4 of 8 years. The z is inflated because the sign-flip null destroys trends: a signal aligned with one
  long trend looks hugely significant. Rule added: every claim needs per-year signs and a leave-one-year-out check.
* S3 far curve, S5 surprise, S6 vol regime: no evidence (|z| <= 3.3, inconsistent signs).
* S4 inventory level: z +1.5 to +2.2 in both spreads at every horizon, positive in both halves, robust to leaving out any year
  (h=5 slope +0.03 to +0.10). Below the bar: no evidence, but the only consistent hint. Sign: stocks ABOVE the seasonal norm are
  followed by the crack RISING.

PRE-REGISTRATION (written before running): one confirmatory test of S4 on 2006-10-01 to 2009-12-31 -- pre-sample history, outside the
proposal's split, so no validation or test data are spent. Same construction and null; h = 5 and 20; both spreads. Success only if
z >= 2.0 (one-sided, positive) in BOTH spreads at h = 20 and the slope is positive at h = 5 in both. Otherwise S4 is dropped.
Result (`results/20261021_signals/confirm_inventory_2006_09.txt`): gasoline h=5 +0.045 (z +0.52), h=20 +0.265 (z +0.83); distillate
h=5 -0.004 (z -0.06), h=20 -0.095 (z -0.63). Fails (needed z >= 2 in both at h=20). S4 dropped. Screen conclusion: no price-derived
or inventory signal predicts the tradable change of these contracts in 2006-2017.

## 2026-10-21 — Agreed deviations implemented; sampler fixed; first look at when the algorithm trades

Deviations from the submitted text (Config defaults; `--likelihood conditional --no-vol-stop` reproduces the submitted version):
1. Exact likelihood (first observation's stationary density) for the MCMC AND the MLE baseline. With the conditional likelihood
   the MLE centre mu = intercept / (1 - phi) fell outside the range of its own window in 17% (gasoline) / 22% (distillate) of
   real fits, and those fits also set every policy's exit; exact: 0% / 0.7%.
2. Entries already past the MLE profit target are excluded (only the plug-in could produce them; 48% of its trades did).
3. Stop at 4 s0 x max(1, 20-day vol / window vol) (the maturity effect drove the stop-outs).
The 20-session cap is unchanged (the group's decision).
Sampler: the plain random walk at 5000 draws under-sampled the long half-life tail (95% quantile 47 vs 66-68 by quadrature) while
R-hat and ESS passed. Now: walk in (log h, log sigma_d, mu), a unit-Jacobian shear of z (same posterior), 1 in 5 proposals 3x
wider, 20000 draws per chain, fits precomputed in parallel; cache tagged _exact_v2. Tails are now unbiased but noisy: across seeds
the 95% half-life quantile spans 59-89 and U spans 0.38-0.46 -- Monte Carlo error near the u0 = 0.5 cut-off is real (the proposal
asks to monitor it). Tests: quadrature agreement for both likelihoods; upper tails of (h, s, m*) at 0.35 of the 90% width.

Development run, final spec, c = $0.05 (`results/20261021_181346_proposal_dev`, anatomy table and figures in the same directory):
* Sharpe: gasoline z2 -0.44, MLE -0.12, plug-in +0.08, filters -0.69 to +0.02; distillate z2 -0.10, MLE -0.22, plug-in -0.01,
  filters +0.15 to +0.40 (best (0.8, 0.5): 32 trades, +$26). 18 filter cells on development data with an 8-year Sharpe SE ~0.35:
  not evidence; validation decides.
* When it trades: m0 ~ 0.3 s0 ($0.77 / $0.92) because costs are tiny relative to volatility, so the baseline signals on 87-88% of
  sessions and is limited only by one bundle and the 20-session hold (12-14 trades a year). Exits: profit 34% / 20%, stop 7% / 5%,
  timeout 59% / 75%. The decision that matters is the centre: the posterior's 5-95% range of each boundary is $14 / $19 wide, and
  the gate (0.8, 1.0) agrees with 44% / 23% of baseline signals ((0.9, 0.5): 14% / 3%), mostly at large, persistent deviations.

## 2026-10-21 — Gate strictness sweep: why the strategy loses, and what the gate actually does

`experiments/hjalmar/gate_sweep.py`, `results/20261021_gate_sweep/` (table, CSV, figure). p0 in {0, .5, .6, .7, .8, .9, .95} x u0 in
{.3, .4, .5, .75, 1, none}, independent runs, development years, final spec, c = $0.05. 84 cells: exploratory only.
* The model over-promises reversion: over each trade's actual holding it promises 17-30% of the entry deviation will close; the
  median realised is 0-16% (often ~0 or negative for gasoline). Win rate ~50% in almost every cell.
* The 20-session cap ends most trades: timeouts 59-100%, rising with strictness. The gate selects deep entries in windows whose
  posterior half-life is long (100-185 sessions), then the rule exits after 20: the posterior and the exit contradict each other.
* U only binds between 0.3 and 0.5 (u0 >= 0.75 equals no cap); u0 = 0.3 leaves 10-16 trades.
* Gasoline: no cell is reliably positive; the few positive cells have <= 16 trades.
* Distillate: the gated runs improve with strictness (p0 0.8: 26-40 trades, +$0.5 to +$1.4 per trade, Sharpe 0.3-0.6), BUT the same
  gate applied to the baseline's own trades does no better than random depth-matched subsets (p0 0.8: -$0.45 vs -$0.41). So the
  gain is not the gate picking better trades; it comes from trading at different times (a blocked entry frees the bundle, which
  later enters deeper). Treat as unexplained and possibly period-specific until validation.

## 2026-10-21 — PRE-REGISTRATION: is the distillate p0 ~ 0.8 band real? (written before running)

The sweep's distillate band (p0 = 0.8 with u0 in {0.4, 0.5, none}: Sharpe +0.58 / +0.40 / +0.31) is checked three ways before any
validation data are used: (a) per-year P&L and leave-one-year-out Sharpe on 2010-2017; (b) cost $0.10 and $0.20; (c) the same three
cells, unchanged, on 2006-10-01 to 2009-12-31 (pre-sample, outside the split; prior constants stay frozen from 2010-2017). The band
counts as robust only if (a) no single year supplies more than half its profit and every leave-one-year-out Sharpe stays > 0,
(b) Sharpe > 0 at $0.10, and (c) all three cells have Sharpe > 0 on 2006-2009. Gasoline's same cells are reported alongside.
Result (`results/20261021_gate_sweep/band_check.txt`): distillate PASSES all three. 2010-17 Sharpe +0.58 / +0.40 / +0.31; top year
32-40% of profit; leave-one-year-out minimum +0.47 / +0.30 / +0.18; at $0.10 +0.48 / +0.28 / +0.26 (at $0.20 +0.21 / +0.02 / -0.02);
2006-09 +0.73 / +0.71 / +0.56 (15-27 trades) against a baseline +0.33. Caveats: the band was chosen after seeing the 84-cell sweep;
2006-09 was favourable to every rule (baselines +0.33 / +0.37); few trades. Gasoline's same cells: 2010-17 -0.22 to -0.29, 2006-09
+0.71 to +0.78 -- inconsistent. Next: is the distillate mechanism nonlinear reversion (large deviations revert, small ones drift)?
Mechanism checks (exploratory; `results/20261021_gate_sweep/nonlinear_check.txt`, `mechanism_check.txt`):
* Not nonlinear reversion: deviations > 2 window sds from the trailing mean CONTINUE (-0.52 sds over 20 days, distillate, z -2.1;
  gasoline -0.44, z -1.6). Not selection among the baseline's own trades (replay = random).
* The gated distillate trades enter deeper (1.56 vs 1.12 s0) where the posterior half-life is LONGER (289 vs 163 sessions); longs
  and shorts both pay (+0.96 / +1.76 per trade vs baseline +0.40 / -0.77).
* The 2006-09 confirmation rests on 2008: $20.0 of $21.7 (15 trades). It passed the pre-registered rule (Sharpe > 0) but would fail
  the concentration rule applied to 2010-17.
Status: the strongest candidate so far, mechanism unexplained. Carry it to validation as the stated primary test, not as a finding.

## 2026-10-21 — Decay weights built; first look shows a centre-vs-certainty tension

Code (~10 lines): `core.ou.gap_stats(y, gaps, w)` takes per-observation weights (weighted sufficient statistics = sum_i w_i log p(y_i |
y_i-1)); the exact likelihood's start term carries w[0]; `JointMH` / `JointMLE(decay=h)` use `decay_weights(n, h)` (newest = 1);
`Config.decay` (None = equal weights, the current spec) and the MCMC cache is keyed on it. Tests: weighted log-likelihood equals a
naive weighted sum with gaps; all-ones changes nothing; weight 2 doubles it. 95 tests pass.
Sanity check (`experiments/hjalmar/decay_check.py`), 252-day windows, decay half-life none / 252 / 126 / 63:
* Effective sample size 252 / 242 / 218 / 160; MLE half-life shortens and is more biased with stronger decay (stable OU, truth 20:
  16.9 -> 11.7), as kappa*T predicts; the real distillate centre moves toward recent prices (23.6 -> 21.8, last price 20.8).
* The posterior's centre uncertainty roughly doubles (sd(mu) at decay 63: stable 4.3 -> 9.8, centre-jump window 0.9 -> 5.7, real
  4.3 -> 9.5) because the decayed start term no longer pins the centre when reversion is slow. Keeping the start term at weight 1
  halves that inflation but anchors the centre to the year-old first price (real window 23.6 -> 24.0, away from recent prices).
  No clean fix inside the OU model: the centre is a long-run quantity and decay removes long-run information. Kept as built (all
  terms decayed). Implication: decay is likely more useful for the scale / volatility (well identified, fast-moving) than for the
  centre; test both before any adoption.

## 2026-10-21 — PRE-REGISTRATION: decay study (A) and learn-while-holding exit study (B) (written before running)

Common: development years 2010-2017, final spec, c = $0.05, both spreads; policies = MLE baseline and the band cells p0 = 0.8 with
u0 in {0.4, 0.5, none}. Metrics per cell: Sharpe, trades, top-year share of profit, leave-one-year-out minimum Sharpe.
A. Decay: none (reference); "all" (weights in every estimate) at half-life 252 / 126 / 63; "vol" (equal-weight fit, s rescaled by
   decay-weighted / equal-weight residual sd) at 252 / 126 / 63. 7 configs x 4 policies x 2 spreads = 56 cells.
B. Exits: "frozen" (the proposal) vs "update" (centre, target and stop re-estimated every 5 sessions while holding), no decay.
   2 x 4 x 2 = 16 cells.
A variant counts as an improvement only if (1) the distillate band's mean Sharpe (3 cells) rises, (2) gasoline's band mean does not
fall, (3) every improved band cell keeps leave-one-year-out minimum > 0 and top year < 50%, and (4) on 2006-10..2009-12 the same
variant beats the reference band mean in both spreads. Otherwise: no evidence, keep the reference.

## 2026-10-21 — MLE was numerically ill-posed (fixed); decay and learn-while-holding studies: neither adopted

BUG FOUND AND FIXED. The joint MLE (3-D L-BFGS) was ill-posed on slow-reversion windows: a flat ridge in (h, s, mu), so the optimiser
stopped wherever floating-point noise left it. Summing identical statistics two ways changed the MLE in 319 of 447 gasoline windows
(e.g. centre $13 vs $65), which moved the baseline's centre, threshold and every exit. Fix (`models/mcmc/metropolis.py`): profile
likelihood -- for a given kappa the best mu and s are closed-form weighted least squares -- maximised over log h on a 2001-point
grid on [1, 2000] sessions, then refined between grid neighbours. Global and deterministic. Tests: reaches at least the best of 40
brute-force L-BFGS starts on half-lives 5 / 40 / 400 for both likelihoods; invariant to how the statistics are summed. 97 tests pass.
With the fixed MLE the distillate band is unchanged (0.58 / 0.40 / 0.31) and gasoline matches the earlier sweep (-0.24 / -0.29 /
-0.22); an intermediate -0.40 had been optimiser noise. The MCMC posterior is unaffected (the MLE only sets its starting points).

Studies A and B (pre-registered above; `experiments/hjalmar/decay_exit_study.py`, `results/20261021_decay_exit_{dev,pre}.csv`):
* Decay "all": distillate band mean 0.43 -> 0.11 (252), 0.22 (126), no trades (63). Fails (1).
* Decay "vol": distillate 0.43 -> 0.43 / 0.46 / 0.44; gasoline -0.25 -> -0.31 / -0.29 / -0.25. Only vol-63 passes (1)-(3), by +0.01.
  2006-09: distillate 0.67 -> 0.28, gasoline 0.73 -> 0.68. Fails (4).
* Exits "update": distillate 0.43 -> 0.45, gasoline -0.25 -> -0.21, baselines -0.22 -> -0.05 and -0.12 -> 0.00; passes (1)-(3).
  2006-09: distillate 0.67 -> 0.63, gasoline 0.73 -> 0.64. Fails (4).
Neither adopted; the reference (equal weights, exits frozen at entry, as in the proposal) stands. Tried: 7 more configurations.

## 2026-10-21 — Why decay and learn-while-holding fail (mechanism diagnostics)

`experiments/hjalmar/why_variants.py`, `results/20261021_gate_sweep/why_variants.txt`. Reference vs all-126, vol-63, exits-update.
* Decay "all" starves the gate through the CENTRE, not the scale. At the baseline's signals posterior sd(mu)/s0 rises 1.6-1.8 ->
  2.4-3.3, median p falls (distillate dev 0.71 -> 0.52), U is unchanged (~0.38: scale-invariant), and the share passing
  (0.8, 0.4) falls 15% -> 3% (distillate) / 25% -> 7% (gasoline). The band trades 26 -> 7 (distillate). Fewer effective
  observations honestly widen the long-run centre, and p measures exactly that. (The adaptive centre does change the BASELINE:
  distillate dev mean net -0.16 -> +0.06, profit exits 20% -> 35%; gasoline -0.12 -> -0.35. Mixed.)
* Decay "vol" is nearly a no-op: the rescaling is 1.05-1.11 at the median (5-95%: ~0.8-1.3), U is scale-invariant and p barely
  moves, so the same trades happen in 2010-17. In 2006-09 the larger 2008 rescaling reshuffled one or two of distillate's 14-15
  band trades (mean win 4.53 -> 3.33), which halves a result built on so few trades. Failure = small-sample path sensitivity.
* Exits "update" has little to learn: over a 20-session hold the 252-day fit's centre moves a median 0.1-0.3 s0 (20 new days are
  ~8% of the window). Its main effect is converting stop-outs (biggest losers, -3.5/trade) into timeouts (stops 5-7% -> 0-4%),
  which helped the 2010-17 baselines; the gated band barely changes either period. The 2006-09 band difference is small and mixed
  across cells (9-15 trades). Read as "no effect", not "harmful".
* The two ideas need each other: learning while holding only has information to use with a short memory, and a short memory
  starves the gate. Within the OU model the centre is a long-run quantity, so recency costs centre certainty either way.
Correction after the MLE fix (`experiments/hjalmar/exec_summary_data.py`, `results/20261021_exec_summary/data.json`): the distillate
band's 2006-09 profit is +11.45 (2008) and +9.78 (2009), not "$20.0 of $21.7 in 2008" -- that figure came from the unstable MLE. The
band's 2010-17 Sharpe is unchanged (+0.58, 26 trades) and 2006-09 is +0.73. Per-trade: distillate band promised 11% of the deviation
back, realised 16%, win rate 85%, all exits by timeout; distillate baseline promised 22%, realised 9%.

## 2026-10-21 — One-month running average as the centre: no reversion toward it

`results/20261021_signals/monthly_centre.txt`. Deviation of the held contract from its 21-session mean (median |X| 0.40-0.51 window sds,
against ~1.1 from the 252-day mean). Slope of the next-h-day within-contract change, sign-flip null, 2010-2017: gasoline z -1.3 / -1.2 /
-0.3 / +0.2 (h = 1 / 5 / 10 / 20), distillate z +0.1 / +0.2 / +0.4 / +0.9. No evidence of reversion toward a monthly average either.
Treating any running average as a known centre also loses the boundary calibration (fixed centre: 12-36% coverage vs ~98% joint).

## 2026-10-21 — Gate (p0 0.8, U <= 0.4) vs the z >= 2 rule, trade by trade; a short bias in the own-contract centre

`experiments/hjalmar/compare_z2.py`, `results/20261021_compare_z2/` (trades.csv, report.txt). Independent runs, 2010-2017, $0.05.
* Totals: distillate gate +35.7 vs z2 -2.7; gasoline gate -20.4 vs z2 -34.7.
* Distillate: when both hold a trade (same direction 100%) z2 nets -15.3 and the gate +6.4; z2-only trades: 10 won +25.3 (we missed),
  8 lost -12.6 (we avoided); gate-only: 9 trades, all won, +29.3, entered at z-scores of ~1 (below z2's 2) -- mostly shorts at $34-37
  in late 2011-2012. 2011-2012 supply +24.0 of the gate's +35.7 (one regime across a year boundary; the per-year check missed this).
* Gasoline: both-held: z2 -36.7, gate -17.9; gate-only: 4 won +20.5, 5 lost -23.0 (2012 shorts at $23-25 as the crack kept rising).
* The gate's rejections of z2 trades are borderline: missed winners and avoided losers have similar p (0.77-0.85) and U (0.41-0.50).
  It does not sharply separate good from bad z2 trades (consistent with the matched replay).
* Short bias: gasoline trades are 89% (gate) / 86% (z2) shorts. The own-contract window is mostly the contract's deferred life, and in
  2010-17 gasoline contracts appreciated as delivery approached (~$0.8/bbl a month inside contracts; DECISIONS 2026-10-12 seasonal
  check), so the fitted centre sits below the price (median $15.0 vs $18.1) and shorts fight the drift. Distillate's centre sits at
  the price (23.1 vs 22.3) and its trades are balanced (15 shorts / 11 longs). This is a structural bias in the fixed-pair centre,
  not a tuning issue; it is the carry effect seen in the 2026-10-12 curve tests.

## 2026-10-21 — PRE-SPECIFIED: what separates z >= 2 winners from losers (feature list fixed before running)

`experiments/hjalmar/z2_anatomy.py` (docstring lists the 12 features and their hypothesised direction). Every z2 trade, 2010-2017 and
2006-10..2009-12, both spreads. Metric: AUC for "won", permutation p (2000), Bonferroni over 12 features (p < 0.004), and the sign on
2006-09 as a check. Exploratory: no rule is changed on this result without its own pre-registered test.
Result (`results/20261021_compare_z2/z2_anatomy.txt`, z2_features.csv): 99 z2 trades (dev 79: distillate 36, win 53%; gasoline 43, win
37%; pre 20). No feature separates winners from losers: pooled-dev AUCs 0.45-0.61, best perm p 0.09 (sessions to deadline, AUC 0.61;
reverses to 0.48 on 2006-09). Winners' and losers' medians are nearly identical on every feature. The posterior's centre features lean
the right way in distillate (p 0.60, centre certainty 0.65, posterior-centre distance 0.67 on dev; pooled 2006-09 0.63-0.69) but not
gasoline (0.47-0.54), and 36 + 20 trades cannot separate that from noise. Reading: a z2 trade's outcome is close to a coin flip given
anything known at entry; the gate's edge in distillate comes from DIFFERENT entries (z ~ 1, far from the posterior centre), not from
filtering z2's.

## 2026-10-22 — Why a fixed-delivery crack future is not an OU even when the margin is

If the spot margin S is OU (dS = -kappa (S - mu) dt + sigma dW), a futures contract for delivery at T is its expectation,
F(t) = mu + e^{-kappa (T - t)} (S_t - mu), and dF = e^{-kappa (T - t)} sigma dW: the reversion drift cancels exactly. The futures price is
a martingale whose volatility rises as delivery approaches (the maturity effect); its reversion is already in the price.
Check (`results/20261021_signals/samuelson_fit.txt`): fitting var(dF) = sigma_L^2 + sigma_S^2 e^{-2 kappa tau} to the crack futures' daily
changes by time to delivery (2010-2017) gives a mean-reverting spot component with half-life ~65 sessions (gasoline) / ~87 (distillate)
plus a permanent component (sd 0.47/day): the margin does revert, and the curve prices it. What is left to trade is only the gap
between the market's priced reversion and the realised one, plus risk premia (carry) -- which the earlier tests found to be ~0 or
the wrong sign for a reversion trade.
Shown, not argued (`experiments/hjalmar/ou_qualification.py`, `results/20261021_signals/ou_qualification.txt`; expiry settlements 2006-2017):
* The margin reverts: monthly AR(1) on deseasonalised expiry settlements, phi = 0.81 (se 0.05) gasoline, half-life 3.2 months; 0.89
  (se 0.04) distillate, 6.0 months. Consistent with the volatility term-structure estimates (65 / 87 sessions).
* The curve prices it: Fama regression of the realised k-month change in the expiring margin on the curve's forecast, b = 1.05 / 1.11 /
  1.10 / 1.00 (gasoline, k = 1/2/3/6 months; |t(b=1)| <= 0.8) and 0.98 / 0.82 / 0.97 / 0.61 (distillate; |t| <= 1.0); R^2 30-62% /
  10-18%. Futures are unbiased forecasts of the reverting margin, so a held contract's change is unpredictable (2026-10-12 tests).
Three-part qualification for any asset: (1) does the underlying revert, (2) does the tradable instrument's price already forecast it,
(3) are the instrument's own changes predictable (with a power check). Crack futures: yes / yes / no -- a reverting margin with
untradable reversion. Distillate's b < 1 at 2 and 6 months (not significant) is the only hint of under-priced reversion.

## 2026-10-22 — Equity residuals: data pulled; split fixed BEFORE any result

Data: WRDS pull (`src/ouspread/data/wrds_equity.sql`, `data/equity.py`), 2000-2024: S&P 500 membership spells (1,087 stocks), daily
CRSP prices/returns/bid/ask (4.74M rows), 11 SPDR sector ETFs + SPY, point-in-time GICS (1,078 of 1,087 stocks), delistings.
Split, fixed now: development 2001-2012, validation 2013-2017, test 2018-2024. Known exposure: early-October exploratory work looked at
equity factor residuals over 2019-2026 with a different construction (results untrusted); the test period is therefore not pristine,
and the paper will say so. Nothing on equities is examined outside 2001-2012 until the protocol is frozen.
First step (pre-specified): the qualification test on 2001-2012 only. For a spread of CURRENT prices (stock minus beta x sector ETF)
there is no forward price to pre-price reversion, so "does it revert" and "is it tradable" become one question: do the residual
spread's future returns depend on its current deviation, and does that survive costs?

## 2026-10-22 — Equity residual qualification (2001-2012): reverts significantly, not tradably after costs

`experiments/hjalmar/equity_qualification.py`, `results/20261022_equity_qualification.{txt,parquet}`. Avellaneda-Lee construction
(60-day regression on the point-in-time sector ETF, OU s-score of the cumulative residual), 1.47M stock-days, 775 stocks, price > $5.
* Reversion is real: Fama-MacBeth slope of the next-day spread return on the s-score -1.6 bp per unit (Newey-West t -4.8); 5 days
  -2.8 bp (t -2.1); 10 days -4.1 (t -1.9); 20 days -5.4 (t -1.4). The classic short-term reversal.
* The fitted OU over-promises by an order of magnitude: median fitted reversion time 7.6 days, promised give-back 12% / 48% / 73% / 93%
  of the deviation at 1 / 5 / 10 / 20 days, realised 1-3%. A 60-day window manufactures fast reversion (the short-window bias again).
* Not tradable at quoted spreads: lowest-minus-highest s-score decile, per position, gross +3.5 / +6.2 / +8.2 / +9.7 bp against a
  median round-trip cost of 13.9 bp for both legs (higher in the extreme deciles): net -28 to -31 bp.
Qualification: reverts yes; tradable after costs no -- as specified (daily closes, quoted half-spreads, this construction). Not
tested: passive (liquidity-providing) execution, intraday data, ETF-vs-NAV, longer estimation windows. Any of those is a new
pre-registered specification.

## 2026-10-23 — Gate band (p0 0.8, U <= 0.4) in 2011-12: confident about where, silent about when

`experiments/hjalmar/gate_band_2012.py` (development data, diagnostic only, no parameter changed).
* Every 2011-12 trade on both spreads was a short of a rising crack; 32 of 33 exited at the 20-session timeout.
* The gate passed them with boundary agreement p 0.81-0.94 and U 0.27-0.40, while the posterior median half-life was 70-410
  sessions: the posterior itself said only ~5-18% of the gap closes within the 20-session hold. Centre uncertainty sd(mu) ~ 0.7-2.8 s0.
* Gasoline 20 trades, -34.9 $/bbl; distillate 13 trades, +24.0. Same bet on both; distillate's largest wins are +11.5 (Nov-Dec 2011)
  and +5.4 (Feb-Mar 2012); 2011-12 is ~2/3 of the distillate band's 2010-17 profit.
Reading: the gate measures whether the price is past the boundary, not whether reversion can happen within the holding period.
A speed condition (posterior probability of reaching the target within the hold) is motivated by this -- but it was seen on
development data, so only validation can count as evidence for it.

## 2026-10-24 — PRE-REGISTRATION: time-to-expiry-aware (Schwartz one-factor) expected-P&L gate, development data only

Motivation: under an OU spot with a constant market price of risk, a futures contract's expected change over a hold h is
E_P[F_{t+h}(T) - F_t(T)] = e^{-kappa(tau-h)} (1 - e^{-kappa h}) (mu_P - mu_Q), independent of how stretched the spread is.
So the model should trade the estimated premium mu_P - mu_Q, not the stretch, and only if it can be earned within the hold.
Model (per spread, arithmetic, USD/bbl): spot factor dX = kappa(mu_P - X)dt + sigma dW; futures
F_t(T) = g(month of T) + mu_Q + e^{-kappa tau}(X_t - mu_Q) + eps, eps ~ N(0, sigma_e^2) iid; g = 12 delivery-month seasonals
summing to 0; tau = sessions to deadline / 252. Kalman filter with X_0 ~ N(mu_P, sigma^2 / 2kappa); session gaps honoured.
Estimation: every `refit` = 5 sessions, on the trailing 252 sessions of ALL contracts with tau <= 1 year that traded in both
legs the session before and are not stale. Linear parameters (mu_P, mu_Q, g) integrated out exactly (flat prior; Gaussian
given the rest); (log half-life, log sigma, log sigma_e) by adaptive random-walk MH with flat priors, log half-life in
[log 1, log 2000] sessions, 4 chains, R-hat < 1.01 and ESS checks as before; 1000 draws.
Trade: the proposal's contract (nearest eligible, >= 26 sessions left). When flat at close t, h = min(20, left - lag - buffer)
sessions; per draw E = e^{-kappa(tau-h)}(1 - e^{-kappa h})(mu_P - mu_Q); q = sign(median E); enter (fill at t+1) iff
P(q E > c) >= p0, c = $0.05 round trip. Exit only at the hold or the delivery buffer (no profit target or stop: the model has
none). Primary: p0 = 0.8 (the band's level). Sensitivity, reported not selected: p0 in {0.5, 0.6, 0.7, 0.9}, c in {0.10, 0.20}.
Reported on 2010-2017 (and 2006-10..2009-12 as a check): per-year net, Sharpe, trades, against z = 2 and the gate band;
plus a calibration test on ALL eligible days (non-overlapping, every 20th session): realised h-day change on predicted E,
slope and t (b ~ 1 = the model's expected P&L is right; b ~ 0 = it has no information). Validation 2018-20 untouched.
Fit check reported before any trading result: sigma_e and the share of curve variance explained; if the one-factor model
fits badly (sigma_e comparable to daily move size), that is reported, and a two-factor model would be a new pre-registration.
* Deviation (before any result): the first full run crashed on a window where the linear-parameter precision was singular
  (a delivery month absent from the window leaves its seasonal unidentified). The flat prior on (mu_P, mu_Q, g) is replaced by
  a vague N(0, 100^2) USD/bbl prior, which keeps every window proper and is negligible elsewhere. Failed fits are recorded.

## 2026-10-24 — RESULT: Schwartz expected-P&L gate. The model fits badly, its expected P&L has no information, primary null

`experiments/hjalmar/schwartz_carry.py`, `src/ouspread/models/schwartz.py`, `tests/test_schwartz.py`, `results/20261024_schwartz/`.
567 fits per spread (1 distillate failure, recorded); converged 91% (G) / 85% (D) of windows.
* Fit check FAILS the pre-registered criterion: sigma_e 0.70 (G) / 0.59 (D) $/bbl exceeds the front contract's daily move sd
  0.53 / 0.47, and daily moves have lag-1 autocorr ~0, so the misfit is persistent curve shape, not iid noise. One factor is
  not enough; posteriors that treat this as noise are overconfident.
* Half-life from the curve: median 190 (G) / 338 (D) sessions. Premium (mu_P - mu_Q) posterior sd median 7.2 / 9.2 $/bbl.
* Calibration (every 20th eligible day): realised 20-day change on predicted E, slope -0.77 (se 0.98) G, -0.22 (1.21) D;
  2006-09 -1.23 (3.76), -0.11 (5.10). Predicted E sd 0.41 / 0.25 against realised sd 3.96 / 2.96: no information.
* Primary (p0 0.8, c 0.05), 2010-17: G Sharpe +0.13, 61 trades, all long, net +12.4 (by year +6.7 +19.1 +14.0 -20.4 0 +3.9
  -5.7 -5.3); D Sharpe -0.16, 22 trades, 91% short, net -6.8. 2006-09: G 3 trades -2.7, D none.
* Sensitivity (reported, not selected): G p0 0.5-0.7 Sharpe +0.48 to +0.70, but 90-99% long and earned in 2011-12 as the
  gasoline crack rose; the same settings lose in 2006-09 (Sharpe -0.03 to -1.13). D negative at every p0 in 2010-17.
Conclusion: the time-to-expiry-aware model does what the math says -- its expected P&L ignores the stretch -- and within 20
sessions it expects ~5% of a premium it cannot estimate (sd 7-9 $/bbl from 252 days). Not tradable as specified. A two-factor
model would be a new pre-registration; it would fix the fit, not the premium's identification.

## 2026-10-24 — Decision anatomy: stretch triggers vs the time-aware model, 2006-10..2017 (diagnostic)

`experiments/hjalmar/decision_anatomy.py`, `results/20261024_decision_anatomy/` (report.txt, half_reversion.png, per-trigger csv).
Triggers = first day of each |z| >= 2 episode on the proposal's contract: 104 gasoline, 85 distillate.
* Reversals are bimodal: of triggers that half-reverted at all, 68% (G) / 81% (D) did so within 20 sessions (median 14.5 / 12);
  58% / 64% of all triggers never half-reverted before delivery.
* Losers at 20 sessions: 85% never half-reverted before delivery (both spreads); only 7-8% reverted after the hold; holding to
  delivery would have rescued 23% (G) / 11% (D). The failure mode is "never", not "too early" or "too short".
* Too early: 52-57% of triggers came before the episode's most stretched day, but the median extra stretch after the trigger is
  0.07 sd (G); distillate losers 0.19 vs winners 0.00 sd.
* The model's "no" is almost never about time: no-time 0 (G) / 1 (D) triggers; it is about the premium. Classes (R20 in the
  reversal direction): G opposite 58 (-0.24), no-edge 44 (+0.26), agree 2 (-0.45); D no-edge 69 (-0.47), opposite 10 (+1.72),
  agree 5 (-0.37). Mixed across spreads, small cells, and the calibration test found no information: read as noise.
* Not only the bad years: stretch triggers earned R20 +0.44 (G) / +0.45 (D) in 2006-09 and -0.12 / -0.36 in 2010-17, with
  negative years spread across 2010-17.

## 2026-10-24 — PRE-REGISTRATION: centre as a latent state (Schwartz-Smith two-factor, Kalman filter + EM), development data only

Motivation: the decision anatomy found the failure is "the stretch never reverts" (85% of losers), i.e. a level shift, not too-short
holds. The proposal's centre is a constant per 252-session window. Replace it by a latent equilibrium level that moves.
Model (per spread, arithmetic USD/bbl, as Schwartz-Smith 2000): S = xi + chi (+ delivery-month seasonal g_m);
dchi = -kappa chi dt + sigma_chi dW (short-term, mean-reverting), dxi = sigma_xi dB (equilibrium level, random walk, no drift);
F_t(T) = g_m + xi_t + e^{-kappa tau} chi_t + a1 (1 - e^{-kappa tau}) + a2 tau + eps, eps ~ N(0, sigma_e^2) (a1, a2 = premia).
Centre = filtered xi_t (with its Kalman variance); stretch = X - centre.
Estimation: EM (Shumway-Stoffer smoother E-step, closed-form M-step where available, numerical for kappa) on an EXPANDING window
(all history from 2006-10 up to t, at least 756 sessions; no window length to choose) of all contracts with tau <= 1y that traded the session before and are not stale, refit EVERY session, warm-started from the previous session's solution (user decision; the first fit uses method-of-moments
starting values and relies on its >= 3.25 years of history to warm up); the state is filtered each session using data up to t only (the smoother is
used inside EM on the past window, never for a trading-day estimate). Stop at relative log-lik change < 1e-6 or 500 iterations. No floor on sigma_xi (user decision): EM's estimate is taken as is,
guarded only at 1e-8 against division by zero; the share of fits with sigma_xi < 1e-3 is reported. If the data say the level does not
drift, the model collapses to the constant-centre OU, and that is the result.
The first fit (2010) therefore has >= 3.25 years; no validation or test data are used.
Fit check, reported first; FAIL (no further analysis) if any: sigma_e >= the front contract's daily-move sd; EM non-convergence in
> 20% of windows; one-step-ahead innovations of the front contract with |lag-1
autocorrelation| > 0.2.
Primary test (no trading result): on every 5th eligible session 2010-2017 (the proposal's contract, h = min(20, left-lag-buffer)),
realised h-session change of the contract on the model's predicted E[F change | state] = the OU give-back (1 - e^{-kappa h})(xi_hat -
X)... computed from the filter, slope and Newey-West (lag 4) t. The same regression with the control centres: proposal's 252-session
MLE centre, rolling median (252), seasonal (same delivery month, same days to expiry, prior 3 years), and the curve-implied centre
(price of the contract 6 months further out). Power rule: if the slope's se exceeds 0.3 the result is called underpowered.
Secondary, on the 189 stretch triggers (|z| >= 2 by the proposal's own measure): the same slope, per year, and whether the
model's stretch size separates winners from losers (AUC, permutation p, as in z2_anatomy.py).
Trading (proposal engine, centre replaced, same gate and exits) is run ONLY if the primary slope is > 0 with a Newey-West t > 2
and beats the proposal's centre; otherwise the calibration is the result. Validation 2018-20 untouched. Parameter uncertainty is not
propagated by EM (point estimates); the filter variance is conditional on the parameters. No MCMC anywhere in this study (user decision 2026-10-24).

## 2026-10-24 — PRE-REGISTRATION v2 (SUPERSEDES the Schwartz-Smith centre design above; nothing was run): Kalman centre + the proposal's MCMC OU

Design (user's): the Kalman filter finds the CENTRE only; the OU (kappa, s) is sampled by the proposal's MCMC on the stretch around it.
1. Centre. Per held contract, local-level filter on its spread settlements X: mu_t = mu_{t-1} + w, w ~ N(0, Q dt); X_t = mu_t + v, v ~ N(0, R)
   (A = C = 1; dt = sessions since the previous settlement). Initialised at the contract's first settlement, variance 1e6 (diffuse).
   Centre used on day t = the FILTERED mean mu_t|t (data up to t), with variance P_t. No smoother in any trading-day quantity.
2. Q and R by EM (Shumway-Stoffer, closed-form M-step), pooled over ALL contracts' histories up to t (expanding window from 2006-10;
   first use 2010, so >= 3.25 years), refit EVERY session, warm-started from the previous session; first fit from method of moments
   Q = R = var(dX) / 2. Stop at relative log-lik change < 1e-6 or 500 iterations. No floor on Q (user decision); guard 1e-8 only.
3. OU. The proposal's JointMH (unchanged settings, 1000 draws, exact likelihood) on the trailing 252 sessions of the stretch
   d_s = X_s - mu_s|s (each day's own filtered centre, as a trader would have seen it), prior centre 0, s_dev as frozen. The posterior
   offset of the OU centre is kept. Centre draws at day t: mu_t|t + offset draw + N(0, P_t). Gate p, U and thresholds as in the proposal
   on these draws.
Fit checks, reported first: EM non-convergence in > 20% of fits = FAIL; Q/R and the Kalman gain over time (reported); CHASING check =
sd(X - filtered centre) / sd(X - constant 252-day centre): if the filter absorbs > 50% of the stretch variance (ratio < 0.7) the OU
is left fitting leftovers and this is reported as a finding (local level + white noise misreads persistent stretches as level moves;
an AR(1)-stretch state would be a new pre-registration). Q ~ 0 (centre frozen) is a finding, not a failure.
Primary test (no trading result), as in the previous entry: every 5th eligible session 2010-2017, realised h-session change on the
predicted (1 - e^{-kappa h})(mu_t|t - X_t), kappa = posterior median; slope and Newey-West (lag 4) t; power rule se > 0.3 = underpowered.
Controls through the same test: the proposal's constant 252-session centre, rolling median (252), seasonal (same delivery month and days
to expiry, prior 3 years), curve-implied (contract 6 months out). Secondary on the 189 stretch triggers (|z| >= 2 by the proposal's own
measure): slope per year, and AUC/permutation of the model's stretch against win/loss. Trading (proposal engine, centre replaced) ONLY
if the primary slope > 0 with NW t > 2 and beats the proposal's centre. Validation 2018-20 and test untouched.
* AMENDMENT to v2 (same day, nothing run; user: the centre must be SLOW, reacting only to structural change): item 1 is replaced by a
  two-part state per contract: centre mu_t = mu_{t-1} + w (Q dt) and stretch chi_t = e^{-kappa dt} chi_{t-1} + eta (V_chi), observed
  X_t = mu_t + chi_t + v (R). kappa is NOT estimated by the filter: it is the previous session's MCMC posterior median (first fit: the
  proposal's constant-centre MCMC on the same window), so the filter knows stretches persist and only a deviation lasting longer than
  the OU allows moves the centre. EM (closed-form given kappa) solves Q, V_chi and R, no floors. Everything else in v2 unchanged,
  except the CHASING check is replaced by: (a) the centre's adaptation half-life (from the steady-state Kalman gain) must exceed the
  stretch's half-life ln2/kappa in a majority of sessions -- if not, centre and stretch are not separable and that is the result;
  (b) the same variance ratio as before, reported. The white-noise local-level version is a pre-registered comparison arm only.
* Deviations to v2 found while testing the filter on SIMULATED data (before any real-data result): (1) EM stop rule: relative
  log-lik change < 1e-9 (not 1e-6), max 20000 iterations: at pooled-data size the likelihood is flat in Q, and 1e-6 stopped at Q = 0.0066
  when the true value and the likelihood maximum were 0.0040 (24000 obs); 1e-9 recovers it. (2) The daily loop starts 2008-12-01, so
  that the first 252-session stretch window of 2010 consists of recorded filtered centres (the filter runs daily from then; the first
  fit has ~2 years of history, not >= 3.25). (3) The MCMC on the stretch refits on the proposal's 5-session anchor schedule (the
  filter and EM run every session); kappa passed to the filter is the latest MCMC median strictly before the session.

## 2026-10-24 — RESULT: Kalman centre (EM) + MCMC OU, as pre-registered v2 + amendment. The centre chases the price; no predictive information

`src/ouspread/models/centre.py`, `tests/test_centre.py` (filter and smoother match brute-force Gaussian conditioning; EM monotone), `experiments/hjalmar/kalman_centre.py`
(daily loop), `kalman_centre_report.py`, `results/20261024_kalman_centre/` (report.txt). 2010-17; 2,016 daily EM fits per spread; validation/test untouched.
* Slowness check FAILS in 100% of sessions: the centre's adaptation half-life (from the Kalman gain) is ~1 session (gain median 0.48 G, 0.77 D)
  against stretch half-lives of 121 (G) and 7 (D) sessions. EM put Q ~ 0.09-0.19 $^2/session: with kappa this small the filter cannot tell a daily
  surprise in the centre from one in the stretch and splits it by relative noise variances. Not separable by timescale from one price series.
* Distillate collapsed to a fixed point: the stretch left around the chasing centre has half-life 7 sessions (constant-centre fit: 168), S2 0.6, and
  the filter absorbs ~90% of the stretch variance (chasing ratio 0.11; gasoline 0.97 pooled, 0.42-1.26 by year). The MCMC then fits leftovers.
* Primary (every 5th session, 403 G / 393 D days): slope of realised 20-session change on the predicted give-back. Kalman -0.06 (se 1.23) G, -0.20
  (0.89) D: no information (underpowered, se > 0.3). Controls: proposal's constant centre +0.89 (se 0.48, t 1.9) G, +0.05 (0.78) D; rolling median
  +0.69 (0.45) G, -0.20 (0.63) D; seasonal -0.13 (0.21) G, -0.05 (0.17) D; curve-implied +0.15 (0.09) G, -0.20 (0.58) D. Predicted sd 0.3-0.5
  against realised 3-4 $/bbl.
* Secondary (88 G / 65 D triggers): Kalman AUC 0.46 / 0.49. Distillate constant centre AUC 0.67 (perm p 0.02), rolling median 0.68 (0.02),
  curve-implied 0.33 (0.02): not Bonferroni-significant over 10 tests; not confirmed.
* Pre-registered trading condition (Kalman slope > 0 with NW t > 2 and above the proposal's centre) NOT met: no trading backtest run.
Reading: as specified the Kalman centre is not slow and not informative. The only hint is the proposal's own constant centre in gasoline (+0.89, t 1.9, positive
in every year), underpowered and one of ten comparisons; consistent with the earlier note that a slow earnable gasoline component cannot be ruled out. A centre
identified by the curve (long-dated contracts reveal the level; Schwartz-Smith) is the untried route and would be a new pre-registration.

## 2026-10-24 — PRE-REGISTRATION: a very slow Kalman local-level centre on the price itself (user's simplification), development data only

User: no EM, no stretch state; run a local-level Kalman filter on each contract's own price with rough Q, R so it is extremely smooth and
reacts only to systematic change. Local level: mu_t = mu_{t-1} + w (Q), X_t = mu_t + v (R = 1; only Q/R matters). Started at the contract's
first settlement. The steady-state gain K solves K^2/(1-K) = Q/R, so the filter is an exponential average of half-life ln2/-ln(1-K); the
speed is the one free number, so ALL of half-life h in {126, 252, 500, 1000} sessions and Q = 0 (the running mean of the contract's whole
history) are reported, none selected. Test: the primary calibration test of the previous entry, same days (every 5th eligible session
2010-17), same outcome, kappa = the proposal's constant-centre MCMC median (as for the other controls), slope with Newey-West (lag 4).
Counts as an improvement of the mean's signal only if its slope > 0 with NW t > 2 AND it exceeds the proposal's constant centre's slope on
the same spread. Validation 2018-20 and test untouched.

## 2026-10-24 — RESULT: very slow Kalman local-level centre on the price: no improvement (`experiments/hjalmar/slow_centre.py`, `results/20261024_kalman_centre/slow_centre_report.txt`)
Slope of the realised 20-session change on the predicted give-back, every 5th eligible session 2010-17 (403 G / 393 D days), kappa = the proposal's.
Gasoline: constant (proposal) +0.89 (se 0.48, t 1.9); slow h=126 +0.66 (0.45), 252 +0.50 (0.43), 500 +0.40 (0.40), 1000 +0.36 (0.39), running mean +0.35 (0.38).
Distillate: constant +0.05 (0.78); 126 -0.12 (0.49), 252 -0.04 (0.32), 500 -0.01 (0.26), 1000 0.00 (0.24), running mean 0.00 (0.23).
The slow centres are genuinely different from the constant one (median gap $0.7-2.2 gasoline, $1.1-4.2 distillate per bbl) yet predict no better: in gasoline the
slope falls as the memory lengthens. Pre-registered criterion (slope > 0 with NW t > 2 and above the constant centre's) met on neither spread.
Reading: a longer-running mean does not add signal on these contracts; if anything the recent past is better than the distant past.

## 2026-10-24 — PRE-REGISTRATION: hindsight (perfect-foresight) study on the training years 2010-17
User: look back at the training data with knowledge of the future to size the prize and locate it, instead of fixating on the centre.
Everything below uses the proposal's contract (nearest eligible), costs c = 0.05, hold <= 20 sessions, one position at a time, 2010-17 only.
(1) Movement: distribution of the realised h-session change y (fill at t+1, h = min(20, left-1-5)): median |y| in $/bbl, as a multiple of c, and of the
    window sd; and the perfect-foresight bound: the maximum total net P&L over non-overlapping trades (any entry day, any exit within the hold, direction
    chosen with hindsight), by dynamic programming, per year, against the realised z=2 and gate-band results in band_check.txt.
(2) Hindsight centre: stretch z = (X - c)/sd_window for c in {the proposal's MLE centre; the contract's full-life mean (A); the mean of the contract's rows
    EXCLUDING the next 21 sessions (B, no mechanical overlap with the outcome)}. First day of each |z| >= 2 episode; reversal trade toward c; R20 = q*y - c.
    Reported: triggers, mean R20, win rate, total, and over every eligible session the regression of y on (c - X): slope and R^2.
(3) Hindsight selection: over the proposal-centre triggers (decision_anatomy), total R20 if only the winners were taken, against taking all.
Reading rule written before running: the bound in (1) shows only that moves are large next to costs; the information is in (2) and (3): if the hindsight
centre gives a large mean R20 and R^2, the prize is in knowing the centre; if it is small, no centre of any kind is the lever and the prize is in
information about WHICH stretches revert (selection), or this framing is wrong for futures.

## 2026-10-24 — RESULT: hindsight study 2010-17 (`experiments/hjalmar/hindsight.py`, `results/20261024_kalman_centre/hindsight_report.txt`)
(1) Movement is large next to costs: median |20-session change| $2.29 (G) / $1.76 (D) = 46x / 35x the round-trip cost, ~1 / 0.7 window sd; 99% of sessions exceed the
    cost. Perfect-foresight bound: 348 / 371 trades, $830 / $665 per bbl over 8 years (~$104 / $83 per year), against realised z=2 -12.7 / -19.3 and gate band -20.4 / +35.7.
(2) A HINDSIGHT centre barely helps. Mean R20 per reversal trade, proposal centre / full-life-mean centre (A) / mean excluding the next 21 sessions (B): gasoline -0.19 / +0.15 / +0.28
    (totals -19 / +14 / +26 $/bbl); distillate -0.19 / +0.04 / -0.14. Over all sessions the 20-session change on (c - X) has R^2 0.010-0.014 (G), 0.001 (D) for every centre, hindsight included.
    Knowing the contract's long-run level explains about 1% of 20-session movement. The centre is not the lever.
(3) Perfect selection among the proposal-centre triggers: take all -10 (G) / -23 (D); winners only +100 / +68 $/bbl (win rate 52% / 42%, mean winner +2.2 / +2.5, mean loser -2.6 / -2.4).
Reading: most 20-session movement in these crack contracts is not a reversion to a long-run level; stretch-reversal trading can reach at most ~$100 of the ~$830 of movement even with
perfect selection. Forward: screen candidate spreads by this hindsight ceiling (R^2 of the h-session change on the hindsight stretch, and movement / cost) before building the machinery on them.

## 2026-10-24 — PRE-REGISTRATION: pre-validation tests of the gate band (development 2010-17 and pre-sample 2006-10..2009-12 ONLY; 2018-20 untouched)
Context: the band (p0 0.8, U <= 0.4) was picked from a 7 x 6 grid per spread (84 cells); distillate +35.7 $/bbl, gasoline -20.4; ~2/3 of distillate's profit is 2011-12.
FROZEN NOW, before any test below is run: the validation spec is the band cell (p0 0.8, U <= 0.4) on BOTH spreads, all other settings as in the proposal engine
(c = 0.05, hold 20, buffer 5, stop 4, exact likelihood, vol-aware stop), run ONCE on 2018-20. No test below may change it; they only set how the evidence is described.
Tests (all net of c = 0.05, Sharpe = sqrt(252) mean / sd of daily P&L including flat days):
 (a) Reality check for the sweep: per spread, the 42 cells' daily P&L; stationary bootstrap (mean block 20 sessions, 5000 resamples) of days with each cell demeaned;
     p-value = share of resamples whose MAXIMUM cell Sharpe >= the observed maximum. Also the band cell's rank among its 42.
 (b) Neighbourhood: the 7 x 6 Sharpe table, and the mean Sharpe of the band's 3 x 3 neighbourhood (adjacent p0 and U values).
 (c) Naive benchmark with the same exits and costs: z >= t of the window MLE centre for t in {0.5, 1, 1.5, 2, 2.5, 3}, plus the plug-in Bertram policy: does the gate beat a plain z-threshold?
 (d) Independent period: the same 42 cells on 2006-10..2009-12 (never used to pick the band): Sharpe of the band and Spearman rank correlation of the 42 cells' dev Sharpe with
     their pre-sample Sharpe (cells are nested, so reported as descriptive).
 (e) Power: the band's trades per year in dev, hence the expected number of trades in 2018-20.
Validation success criterion (written now): PRIMARY = distillate band net P&L > 0 over 2018-20 with mean net per trade > 0; gasoline band reported as the control, not part of the criterion;
the result is called inconclusive, whatever its sign, if the distillate band takes fewer than 6 trades.

## 2026-10-24 — RESULT: pre-validation tests of the gate band (`experiments/hjalmar/prevalidation.py`, `results/20261024_kalman_centre/prevalidation_report.txt`); 2018-20 untouched
Distillate: (a) the band is the best of 42 cells (Sharpe +0.58) but the reality-check p = 0.19 (null 95th percentile of the max +0.80): not significant once the search is counted.
  (b) p0 = 0.8 is positive at every U (+0.17 to +0.58) and p0 0.7-0.95 mostly positive (0.01-0.40): a plateau at high p0, 3x3 neighbourhood mean +0.21 (min -0.06).
  (c) plain z-thresholds with the same exits: +0.01 (0.5), +0.11 (1), -0.16 (1.5), -0.05 (2), -0.60 (2.5), -0.23 (3); plug-in Bertram -0.22: the gate beats them in dev.
  (d) 2006-09: band +0.73, but 100% of the 42 cells are positive there, so that period does not discriminate; Spearman(dev, pre) +0.24. (e) 26 trades in dev -> ~10 expected in 2018-20.
Gasoline: dev Sharpe scattered between -0.47 and +0.31 across the grid, band -0.24 (neighbourhood mean -0.10); reality-check p = 0.56; Spearman(dev, pre) -0.71; ~14 trades expected.
Reading: the distillate band is a plausible ridge, not a confirmed effect; gasoline shows nothing. 2018-20 with ~10 trades gives a coarse check only. Frozen validation spec unchanged.

## 2026-10-24 — PRE-REGISTRATION: loosening the gate to let trade counts grow (`experiments/hjalmar/gate_ladder.py`), development 2006-10..2017-12 pooled; 2018-20 untouched
User: loosen the gate slightly to see whether the law of large numbers kicks in. Ladder of four gate levels, all else as the proposal engine: L1 = the band (p0 0.8, U <= 0.4);
L2 = (0.7, U <= 0.5); L3 = (0.7, no U cap); L4 = (0.5, no U cap). Per level and spread: trades, mean net per trade with its standard error and t, win rate, total $/bbl, daily Sharpe,
per-trade sd, and trades needed for t = 2 at the observed mean and sd, ((2 sd / mean)^2). Chart: running mean net per trade against trade number. No cell is chosen from this: the frozen
validation spec (the band) is unchanged. Reading rule: if the per-trade mean falls toward zero as trades are added, the band's edge is concentrated in the few strictest trades and
cannot be scaled; if it holds near its band value with a shrinking standard error, the LLN is working and loosening is an option for validation design (a new pre-registration).

## 2026-10-24 — RESULT: gate ladder, development 2006-10..2017-12 (`results/20261024_kalman_centre/gate_ladder_report.txt`, `gate_ladder.png`); 2018-20 untouched
Distillate: L1 band 42 trades, +1.33 $/bbl per trade (se 0.54, t +2.5), win 69%, Sharpe +0.62; L2 (0.7, U<=0.5) 90 trades +0.15 (se 0.39); L3 (0.7, no cap) 109 trades +0.20 (0.34); L4 (0.5, no cap) 134 trades +0.02 (0.29).
Gasoline: L1 47 trades -0.07 (0.70); L2 101 trades -0.18 (0.39); L3 107 trades -0.10 (0.37); L4 130 trades +0.12 (0.31).
The 48 extra trades L2 adds to L1's 42 earn about -43 $/bbl in total: the loosened gate's added trades are zero-mean. Running means converge toward 0 (+0.0 to +0.2) for every loose level and both spreads.
Per the reading rule: the band's edge, if real, sits in the strictest ~40 trades and does not scale by loosening. The band's pooled t of 2.5 is in-sample for a cell chosen from 84 (dev-only reality-check p = 0.19), so it is not a confirmation. Frozen validation spec unchanged.

## 2026-10-24 — PRE-REGISTRATION: ground-truth simulation of a moving centre, and what is identifiable (written before any code was run)
Handoff mission item 1. Question: with the truth known, (i) which of kappa, s, the centre and the centre's drift can one price series identify, and
(ii) how much could ANY better estimator add over the proposal's window posterior, measured against oracles. Code: `models/moving_centre.py`,
`experiments/hjalmar/truth_sim.py`, `experiments/hjalmar/identifiability.py`.
Model family: X_t = mu_t + chi_t; centre mu a random walk with sd tau per session;
stretch chi an OU(kappa, s). tau = r s / sqrt(252): r = how far, in stretch sds, the centre wanders in a year (random-walk sd). r = 0 is the proposal.
Posteriors are computed by exact quadrature, not by MH, in this study: JointMH targets the same posterior and was validated against quadrature
(tests/test_mcmc.py), one JointMH fit takes 0.84 s (measured) against ~10 ms for the grid, and quadrature has no Monte Carlo error. An MH sampler on
the moving-centre posterior is built too and must match the grid (a test). Priors as the proposal: log h ~ U(log 1, log 2000), log(s/s_dev) ~ N(0, 1.5^2);
r ~ HalfNormal(1) (the math page's "slow" prior); centre: FLAT (a diffuse start) instead of N(mu_dev, (5 s_dev)^2) -- a stated simplification, negligible
at that width under the exact likelihood. Moving-centre likelihood = Kalman filter over (mu, chi) with a diffuse centre; s (via the daily vol sigma_d) is
integrated by Laplace because every variance in the model scales with sigma_d^2; grid log h: 61 points on [0, log 2000]; r: 0 to 4 step 0.125.
Worlds (unit: s = 1 at the start; round-trip cost c = 0.02 s, i.e. $0.05 on s ~ $2.5, the cracks' c/(sqrt2 s) ~ 0.014):
  W1 constant  OU, half-life 40, centre 0.
  W2 drift     centre random walk with r = 1; log h and log s random walks with sd 0.5 and 0.3 per 252 sessions, reflected into h in [10, 160], s in [0.5, 2]; start h 40, s 1.
  W3 regime    regimes of Exp(mean 500) sessions; at a switch the centre jumps N(0, 2^2) s, h is redrawn log-uniform on [20, 120], s multiplies by exp(N(0, 0.3^2)) (reflected into [0.5, 2]).
  W4 crack-like  one futures contract per path on a reverting margin (DECISIONS 2026-10-22 Samuelson fit): daily change = 0.47 eps + e^{-kappa tau} 0.88 eta, spot half-life
               75 sessions, tau = sessions to delivery, life 300 sessions, USD/bbl, c = $0.05, s_dev = 2.5. A martingale: nothing is predictable.
W1-W3: 100 paths, 1000 sessions of history then 1000 trading sessions. W4: 400 contracts; trading when >= 26 sessions left and >= 252 of history (sessions 252-274).
Estimators, refit every 5 sessions (anchors) on the trailing window ending at the anchor:
  WIN252   the proposal: constant centre, exact likelihood, window 252.
  WIN1000  the same on 1000 sessions (information-matched control for MC1000; not available in W4).
  DEC252   WIN252 with decay weights, half-life 126 sessions (Config decay "all", as built 2026-10-21): a quasi-posterior.
  MC252, MC1000  moving centre (r free), windows 252 and 1000 (MC1000 not in W4).
  RBPF     particle filter over (log kappa_t, log s_t) random walks with an exact Kalman filter over (mu, chi) inside each particle, 2000 particles, run from the
           path's first session; hyperparameters FIXED at W2's true rates (r = 1 relative to s_dev, sd 0.5 / 0.3 per 252 sessions) in every world, i.e. the best
           case for particle MCMC, which would have to learn them.
  O-theta  oracle parameters: the true current kappa, s, tau in the moving-centre Kalman filter on the trailing 1000 sessions (W3: tau = 0 on the data since the
           last switch, i.e. it knows WHEN the regime changed, not the new centre). The best any parameter estimator could do. Not defined in W4.
  O-state  the true centre, kappa and s (W4: knows the change is unpredictable, never trades).
Scores, at anchors in the trading span:
  M1 centre: RMSE of the posterior-mean centre minus the true centre, in true-s units; 90% interval coverage.
  M2 parameters: median |log error| of posterior-median half-life and s; 90% coverage of log h.
  M3 calibration: at anchors where the point rule signals (|X - centre| >= m*(s)), the posterior-predictive probability (400 draws, simulated forward, future
     centre drift included) that X reaches halfway to the estimated centre within sessions t+1..t+21; outcome on the realised path. Mean predicted vs realised,
     Brier score, calibration slope (OLS of outcome on predicted: 1 calibrated, 0 no information).
  M4 P&L: the proposal's rule with each estimator's posterior medians (point policy) and with the band gate (p0 0.8, U <= 0.4; gate policy): enter at
     |d| >= m*, not beyond 4 s; fill next session; exits frozen at entry (profit at the far boundary, stop 4 s, timeout 20 sessions); cost c per round trip.
     Net per trade (s units; W4 $/bbl), total per path, and the paired per-path difference against WIN252 with its standard error.
  M5 (MC only) posterior of r: median and P(r > 0.5).
Reading rules (written now): "a better estimator could add" = O-theta minus WIN252 (parameters) and O-state minus O-theta (state). MC counts as better than
WIN252 only if it improves centre RMSE AND point-policy P&L by > 2 paired SE in W2 or W3 without losing > 2 SE in W1. In W4 every positive net is noise (a
martingale); what is scored is how often each estimator trades and how calibrated it is.
Identifiability (same code base):
  (a) Whittle Fisher information of the daily changes for (log kappa, log sigma_d, tau^2) at tau = 0: minimum detectable r (one-sided 5%, power 80%, i.e.
      2.49 standard errors of tau^2) for h in {10, 20, 40, 80, 160} and T in {252, 1000}, and the correlation of the tau^2 and log kappa estimates.
  (b) Simulation check, h = 40: likelihood-ratio statistic of r = 0 against r > 0 (profiled on the grid), null 95% quantile from 200 r = 0 windows, power at
      r in {0.5, 1, 2, 4} (200 windows each), T in {252, 1000}; and the median posterior P(r > 0.5).
  (c) Step shift: W1 with a centre step of delta in {1, 2, 4} s at trading session 500 (100 paths each): per estimator, sessions until the across-path median
      centre estimate covers half the step; the noise side of the trade-off is W1's centre RMSE.

## 2026-10-24 — PRE-REGISTRATION: hindsight-ceiling screen of more spreads, 2010-17 only (written before running)
Handoff mission item 2. Spreads, fixed now (contract-level, one delivery month held fixed, never differenced across contracts; via experiments/hjalmar/spread_data.py):
references gasoline and distillate cracks; 3-2-1 crack; gasoline minus distillate 42 (RB - HO); calendar spreads month M minus M+1 and M minus M+6 for CL, RB, HO
(RB, HO in $/bbl); Brent-WTI (previously tested 2026-10-12). Gas oil vs HO is excluded before running: ICE gas oil settles ~2 hours before NYMEX, and
asynchronous closes manufacture reversion. Crush excluded: no defensible cost in $/bu without inventing one.
Held contract: nearest delivery month with >= 26 business days to the earliest leg's last trade, both legs traded the previous day, >= 252 prior settlements.
Outcome y = X_{t+21} - X_{t+1} inside the held contract (h = 20, fill at t+1), every eligible day 2010-2017. Cost c = $0.05/bbl round trip for every spread
(1 bbl long + 1 bbl short of legs; also reported at $0.02, since calendar spreads trade as listed instruments).
  S1 movement: median |y| / c.
  S2 hindsight ceiling: R^2 of y on (centre - X_t), centre = the contract's mean EXCLUDING (t, t+21] (B) and its full-life mean (A). Both centres contain the
     contract's FUTURE, which is built on X_{t+21}, so even a martingale shows R^2 > 0 (a mechanical leak the 2026-10-24 hindsight study did not remove).
     Hence the null: increments sign-flipped (one coin per date shared by all contracts), levels rebuilt from each contract's first settlement, centres
     recomputed, 200 surrogates. Excess R^2 = R^2 - null mean, z = excess / null sd.
  S3 variance ratio VR(20) of within-contract changes (centre-free, hindsight-free), same null.
  S4 the feasible signal: slope of y on the deviation from the trailing 252-session mean (reversion.py's test), same null.
  Power: every contract replaced by an OU path with the contract's own daily volatility, half-life 60 and 120 sessions, through S2-S4.
Verdict rule: a spread has a meaningful ceiling iff excess R^2 (centre B) >= 0.05 with z >= 3, the excess is >= 0.025 in both halves (2010-13, 2014-17),
and median |y| >= 10 c. (Against a known centre an OU with half-life 120 has R^2 = (1 - e^{-20 kappa})/2 ~ 0.055.) A spread that passes goes to the
machinery only through a new pre-registration. Validation 2018-20 untouched for every spread.

## 2026-10-24 — PRE-REGISTRATION: validation power analysis (development trades only; 2018-20 untouched)
Handoff mission item 3. No new data. Inputs: the band's development trades (2010-17 and pooled 2006-10..2017). For the frozen criterion (distillate band net
> 0 and mean per trade > 0, inconclusive below 6 trades): the probability of "success" if the true per-trade mean is (a) the development mean, (b) half of it
(a winner's-curse shrink), (c) zero; by bootstrap of development trades re-centred to each mean, at the expected trade counts for 2018-20 (~10) and for
pooled 2018-25 (~26, which departs from the split and is NOT run: Hjalmar decides). Reported as the likelihood ratio a "success" or "failure" carries.

## 2026-10-24 — RESULT: identifiability of a drifting centre (`experiments/hjalmar/identifiability.py`, `results/20261024_truth_sim/identifiability.txt`)
Deviations from the pre-registration, all made before any result was used to choose anything: (1) the pre-registered local Fisher formula (2.49 SE of tau^2
at tau = 0) overstated power ~3x in LR terms away from 0 (simulation (b) disagreed), because information about tau^2 collapses once the centre's floor
dominates the low frequencies; (2) the Whittle approximation then UNDERSTATED it ~10x in noncentrality at T = 1000 (sharp spectral features near frequency
0); (3) the exact Gaussian KL between the laws of the daily changes (Toeplitz covariances) matched the simulation (h 40, T 1000: 11/20/21/12% vs simulated
12/21/22/18% at r 0.5/1/2/4) and is what is reported; (4) the LR in (b) is profiled on an absolute grid of tau / sigma_d, because the pre-registered grid in
r = tau sqrt(252) / s is coarse at long half-lives, where s is large (it gave LRs ~3x too small).
* T = 252 (the proposal's window): a drifting centre is NOT detectable at any half-life 10-160 or drift r 0.25-8 (power 5-21%; <= 11% for h >= 20). The
  posterior of r equals its prior (mean 0.82-0.90 for true r 0-4; prior 0.80).
* T = 1000: 80% power only for half-life 10 at r ~1-2 (78-91%); h = 20: <= 51%; h >= 40: <= 21%. T = 4000 (16 years): h <= 40 at r 0.5-2.
* Detectability is NOT monotone in r: when the centre wanders a lot, the stretch becomes the invisible part (h 20, T 1000: 18 / 42 / 51 / 29 / 11% at r 0.5-8).
* A constant-centre fit absorbs a drifting centre as SLOWER reversion: true h 40 with r 1 / 2 / 4 is reported as h 51 / 83 / 225 (T 252) and 70 / 163 / 578
  (T 1000). The real cracks' posterior half-lives (70-410 sessions) are therefore equally consistent with a slow stretch and with a faster stretch around a
  wandering centre; one price series cannot say which.
Reading: the open concern in the handoff is confirmed and quantified. From one series and a 252-session window, "where is the centre and is it moving" is
answered by the prior, not the data.

## 2026-10-24 — RESULT: hindsight-ceiling screen, 2010-17 (`experiments/hjalmar/ceiling_screen.py`, `results/20261024_ceiling_screen/`)
NO spread passes the pre-registered rule. Excess hindsight R^2 (centre B, over the sign-flip null, which carries the same future-leak; null mean 0.010-0.017):
cracks -0.002 / -0.015 (gasoline / distillate), 3-2-1 -0.016, Brent-WTI -0.014, calendars CL M-M1 +0.040 (z 2.4), CL M-M6 +0.003, RB M-M1 -0.003, RB M-M6 +0.006,
HO M-M1 +0.008, HO M-M6 +0.026; gasoline - distillate +0.066 (z +4.4). Movement: median |20-session change| 35-46x the cost for the cracks, 3-4x for the one-month
calendars (8-10x at $0.02), 15-30x for six-month calendars. VR(20) 1.00-2.57, never significantly below 1 (|z| <= 1.4). Feasible trailing-centre slope: only
gasoline - distillate is clearly negative (-0.33, z -2.8); all others |z| <= 1.9.
* The one candidate, gasoline - distillate (42 (RB - HO), same delivery month), fails the halves rule: excess +0.094 in 2010-13, +0.013 in 2014-17.
* Power is weak: the OU-replaced contracts give excess R^2 -0.004 to +0.17 at half-life 60 and -0.011 to +0.11 at 120 (one draw per spread): the hindsight centre
  is itself estimated from one contract's life, which attenuates the R^2 an OU would show against a known centre (0.10 / 0.055). The screen can flag reversion
  faster than ~60 sessions; it cannot rule out slower reversion. Correction to the 2026-10-24 hindsight study: its centre B was not free of overlap with the
  outcome (it includes the contract's future after t+21, which is built on X_{t+21}); its R^2 0.001-0.014 sits at or below the martingale null here (0.012-0.016),
  so the conclusion (the centre is not the lever) stands and becomes stronger.

## 2026-10-24 — RESULT: validation power (`experiments/hjalmar/validation_power.py`, `results/20261024_truth_sim/validation_power.txt`); 2018-20 untouched
Distillate band development ledger 2010-17: 26 trades, mean +1.37 $/bbl, sd 3.23 (pooled 2006-10..2017: 42, +1.33, sd 3.48). Expected 9.8 trades in 2018-20.
Under the frozen criterion (net > 0, mean > 0, inconclusive below 6 trades): P(success) 0.85 if the true mean is the development mean, 0.69 at half of it, 0.44 at
zero; P(inconclusive) 0.08. So a success multiplies the odds of an edge by only x1.6-1.9 (a coin flip passes 44% of the time); a failure by x0.15-0.47.
A one-sided t > 1.645 is far more diagnostic (likelihood ratio x5-11) but is reached only 19-41% of the time even if the edge is real.
Pooled 2018-25 (~26 trades; NOT run, departs from the split): success x1.8-2.0, failure x0.02-0.26, t > 1.645 x7-18 with power 0.30-0.74.

## 2026-10-24 — PRE-REGISTRATION: one confirmatory test of gasoline - distillate on 2006-10..2009-12 (pre-sample; written before running)
The screen's only candidate. Same construction as the screen (held contract >= 26 sessions left, >= 252 prior settlements, sign-flip null 200), period
2006-10-01..2009-12-31, which is outside the proposal's split (no validation or test data). Success only if the trailing-centre slope at h = 20 is negative with
z <= -2 AND the slope at h = 5 is negative AND the excess hindsight R^2 (centre B) is positive. Otherwise gasoline - distillate is dropped. Also reported, as
diagnostics for the 2010-17 hint: per-year trailing slopes at h = 20 and the leave-one-year-out minimum (the 2026-10-21 rule).
Result (`experiments/hjalmar/confirm_rbho.py`, `results/20261024_ceiling_screen/confirm_rbho.txt`): NOT confirmed, gasoline - distillate dropped. 2006-10..2009-12
(511 eligible days; no eligible 2007 days -- a coverage gap, contracts lacking 252 prior joint settlements): trailing slope +0.29 (z +1.6) at h = 20 and +0.10 (z +1.4)
at h = 5 -- the opposite sign; excess R^2 -0.077. In 2010-17 the slope was negative in 7 of 8 years and every leave-one-year-out slope stayed negative (-0.14 to
-0.44): consistent in-sample, reversed out of sample. Screen conclusion: no spread in the list has a hindsight ceiling worth building the machinery on.

## 2026-10-24 — RESULT: ground-truth simulation (`experiments/hjalmar/truth_sim.py`, `results/20261024_truth_sim/report.txt`, anchors/trades/shift parquet)
Run exactly as pre-registered (100 paths W1-W3, 400 contracts W4, 100 paths per step size). Units: s (stretch sd) per 1000 trading sessions; W4 $/bbl per contract.
Point policy, total P&L per path and paired difference vs WIN252 (SE):
| | O-state | O-theta | WIN252 | WIN1000 | MC252 | MC1000 | RBPF | DEC252 |
|---|---|---|---|---|---|---|---|---|
| W1 constant | 11.21 (+2.48, 0.40) | 10.26 (+1.52, 0.41) | 8.74 | 10.15 (+1.42, 0.40) | 9.00 (+0.27, 0.26) | 9.71 (+0.98, 0.36) | 9.25 (+0.52, 0.34) | 5.78 (-2.96, 0.42) |
| W2 drift | 15.32 (+3.53, 0.60) | 11.53 (-0.26, 0.48) | 11.79 | 9.53 (-2.26, 0.85) | 11.60 (-0.19, 0.32) | 11.33 (-0.46, 0.47) | 11.68 (-0.11, 0.43) | 9.36 (-2.43, 0.53) |
| W3 regimes | 12.17 (+4.67, 0.59) | 9.90 (+2.39, 0.60) | 7.50 | 6.20 (-1.30, 0.63) | 7.87 (+0.36, 0.36) | 7.42 (-0.09, 0.49) | 6.28 (-1.22, 0.66) | 6.26 (-1.24, 0.46) |
| W4 crack-like ($/contract) | 0 (never trades) | -- | -0.28 | -- | -0.35 (-0.07, 0.10) | -- | -0.30 (-0.03, 0.09) | -0.32 (-0.04, 0.21) |
Centre RMSE (true-s units) WIN252 0.56 / 0.90 / 1.01 (W1/W2/W3); per-path paired difference MC252 +0.066 (0.004) / -0.089 (0.014) / -0.127 (0.020); MC1000 -0.107 / -0.062
/ -0.060; RBPF +0.039 / -0.115 / +0.340; WIN1000 -0.243 / +0.427 / +0.554; O-theta -0.249 / -0.148 / -0.395. Half-life |log error| at T 252: 0.80-0.89 for every
window posterior (a factor ~2.3); s error about half of it (0.32-0.47), as ERROR_ANALYSIS found. Posterior mean r: 0.72-0.91 in every world (truth 0 in W1, 1 in W2;
prior mean 0.80) -- the drift is not learned, as the identifiability result predicts.
* Reading rule: MC is NOT better than WIN252. It improves the centre where the centre moves (W2, W3: > 6 SE) and costs centre accuracy where it does not (W1), but
  the P&L differences are within 2 SE in every world.
* What any better estimator could add: in W1, 17% of P&L from knowing the parameters (+1.52), and a 1000-session window gets almost all of it (+1.42); in W2
  NOTHING from parameters (the oracle-parameter trader earns -0.26 vs the plain window) and +3.53 (30%) from knowing the exact centre, which no feasible method
  approaches; in W3 +2.39 (32%) from parameters plus the switch dates, of which MC252 gets +0.36 (n.s.). Better centre estimates pay only when they become nearly
  exact: O-theta's centre is 0.15 s better than WIN252's in W2 and earns nothing. In W4 (the cracks' structure) the ceiling is zero for every method; the gate's
  only effect is trading ~5x less (0.2-0.4 vs 1.8 trades per contract).
* The band gate (p0 0.8, U <= 0.4) on 252-session windows is essentially shut on OU worlds with half-life 40 (1.2-4.0 trades per 1000 sessions against ~46 for the
  point policy): U <= 0.4 needs kappa T far above 252/40. On 1000-session windows it trades 15-38 times and raises net per trade (W1 WIN1000 +0.28 vs +0.22) but
  lowers the total for every estimator in every world (W1-W3): fewer, better trades, less money, as on 2026-10-08.
* Calibration of P(half-reverts within 20 sessions): oracles slope 0.87-1.00; window and moving-centre posteriors 0.26-0.87 (WIN252 0.51 / 0.81 / 0.83). In W4 every
  method's prediction sits near the martingale's true probability (~0.5): the event is reached half the time by chance, so it does not discriminate there.
* Step shift (median sessions to cover half a step of 1 / 2 / 4 s; noise = W1 centre RMSE): WIN252 145 / 135 / 125 (0.56); WIN1000 460 / >495 / 480 (0.32);
  MC252 90 / 40 / 30 (0.63); MC1000 145 / 80 / 55 (0.46); RBPF 85 / 90 / 110 (0.60); DEC252 0 / 0 / 0 (0.81: its centre chases the last prices, so it "moves" at once and
  is the noisiest when nothing happens). MC1000 dominates WIN252 on both lag and noise -- the moving centre tracks better -- yet that does not reach P&L.
Caveats: one cost level (c/(sqrt2 s) ~ 0.014, the cracks'), one half-life (40), the proposal's 20-session cap; O-theta in W2 holds the current parameters fixed over its
1000-session window (an approximation to the oracle); RBPF hyperparameters are oracle values (its best case).

## 2026-10-25 — Handoff mission (2026-10-24) closed: the four answers, written up in `report/research_log/FRAMEWORK.md`
1. Ground truth: a drifting centre is not identifiable from one series at T = 252 (and only for fast stretches at T = 1000); a constant-centre fit reports it as
   slower reversion. Better estimation is worth at most ~17-32% of P&L where reversion is real, mostly unreachable when the centre drifts, and zero on a
   crack-like martingale. The moving-centre MCMC tracks shifts better but is not better on P&L by the pre-registered rule.
2. Screen: no spread in the pre-registered list has a meaningful hindsight ceiling; the one candidate (gasoline - distillate) reversed on 2006-09.
3. Validation: keep the frozen spec; a success moves the odds by only x1.5-1.9. More power needs the validation-then-test pooled reading, which departs from the split
   and must be decided by Hjalmar before 2018-20 is opened. Nothing was run on 2018-20 or 2021-25.
4. Framework: `report/research_log/FRAMEWORK.md`.
Code added: `models/moving_centre.py` (+ `tests/test_moving_centre.py`), `experiments/hjalmar/{identifiability,truth_sim,ceiling_screen,confirm_rbho,validation_power}.py`.

## 2026-10-25 — PRE-REGISTRATION: asset sweep, "is the setup right but the spread wrong?" (written before any of it was run)
Motivation (FRAMEWORK.md section 5): Bertram + MCMC can only earn where the TRADED price itself reverts and cost is not negligible against volatility.
Fixed-delivery futures spreads are martingales by construction (2026-10-22), so the prior for every futures spread below is "nothing"; the sweep closes
the question across every contract in the Datastream pull. Equity spreads of spot prices that are claims on the same cash flows (twin share classes, an ETF
against its constituents) are where reversion can be in the traded price. Splits: futures development 2010-17 (pre-sample 2006-10..2009-12 for confirmation
only); equities development 2001-2012. Validation and test untouched for every asset. No new data are pulled tonight (a WRDS login sends a Duo push to
Hjalmar's phone); a pull for the morning is prepared instead.
A. FUTURES (`experiments/hjalmar/futures_sweep.py`). Universe, fixed now: (i) a calendar spread for every contract code with data from 2009 or earlier:
   the nearest eligible contract minus the next listed contract; (ii) the listed spread contracts GZ, RBB, HOB, ARE as single instruments; (iii) economically
   linked pairs: Brent-WTI; gold/silver, platinum/palladium, gold/platinum (log ratios); soybean crush (ZM, ZL, ZS); corn/wheat, Chicago/Kansas wheat,
   soybeans/corn, oats/corn (log ratios); live/feeder cattle, hogs/corn (log ratios); 2y/5y, 5y/10y, 10y/30y Treasury (log ratios); EUR/CHF from 6E and 6S;
   e-mini S&P/Nasdaq (log ratio). Excluded before running: gas oil against NYMEX legs (ICE settles ~2 h earlier: asynchronous closes manufacture
   reversion), contracts starting after 2009 (RTY, LBR, UB) except the listed crack contracts.
   Held contracts: each leg its nearest contract with >= 26 sessions to last trade, >= 252 prior settlements, volume the previous session (calendar: leg 2 =
   the next listed contract after leg 1's). Contracts are held fixed over each date's window and outcome; never differenced across contracts.
   Statistics, every eligible date 2010-17: b20 = slope of the next-20-session change (fill t+1) on the deviation from the trailing 252-session mean, both in
   units of the trailing sd (reversion.py); also b5, b20 with a 63-session centre, VR(5), VR(20). Null: 200 sign-flip surrogates (one coin per date, all legs).
   PASS rule: b20 z <= -3.3 (or VR(20) z <= -3.3), negative in both halves (2010-13, 2014-17), in >= 6 of 8 years, and every leave-one-year-out slope < 0.
   A pass then needs a confirmatory 2006-10..2009-12 run (same statistic, z <= -2) before any trading backtest. Cost, for passers only: 2 ticks per leg per
   round trip, the tick inferred from the data (smallest frequent price increment).
B1. TWIN SHARE CLASSES (`experiments/hjalmar/equity_twins.py`). Twins found in the existing CRSP pull without names: pairs of distinct permnos whose daily
   returns correlate >= 0.95 over >= 500 common days in 2001-2012. Spread = difference of cumulative log total returns (dividends included). Statistics as A
   at h = 1, 5, 20 plus VR(5), VR(20); null = sign-flipped spread increments; cost = both legs' quoted spread (ask - bid) / mid per round trip (median over the
   pair's days). A twin counts as tradable-reverting if b5 z <= -3 and the gross reversion of a 1-sd deviation over 5 sessions exceeds the round-trip cost.
   Tradable twins then get the Bertram + MCMC machinery on 2001-2012 (point policy and band gate, frozen exits, cost as above) in a follow-up run.
B2. SPY AGAINST ITS SECTOR BASKET (same script). Basket = the sector SPDRs with weights from a trailing 252-day least-squares regression of SPY returns on
   sector returns (sum constrained to 1, refit monthly, applied out of sample); spread = cumulative log return of SPY minus the basket. Same statistics; cost =
   SPY's quoted spread plus the weighted sector spreads.
C. DESIGN MAP (`experiments/hjalmar/design_map.py`). Simulated OU, constant parameters: where does the posterior machinery add over the point estimate
   and over z = 2? Grid: half-life {5, 10, 20, 40, 80} x c/(sqrt2 s) {0.01, 0.1, 0.3, 1}, window 252, 60 paths per cell. Policies: oracle, WIN252 point,
   WIN252 band gate, z = 2 (window mean and sd). Reported: P&L per 1000 sessions and the gap to the oracle. Placed on the map: each tested asset's fitted
   half-life and cost ratio. This says which asset properties to look for.

## 2026-10-25 — RESULT: futures sweep A, 2010-17 (`experiments/hjalmar/futures_sweep.py`, `results/20261025_sweep/futures_2010_2017.{csv,txt}`)
Clarification before running: leg 2 of a calendar spread also had to trade the previous session (gold and others list thin serial months).
45 spreads produced statistics; 14 produced none (only 0-102 eligible dates): quarterly contracts (ES, NQ, ZT, ZF, ZN, ZB) live fewer than 252 sessions,
gold / platinum / palladium / feeder cattle / rice "next listed" contracts are thin serial months with no volume, ARE starts 2013. 
PASS (pre-registered rule): OJ calendar b20 -0.36 (z -4.3), cocoa calendar -0.49 (z -4.2), soybean-oil calendar -0.22 (z -4.0); all negative in both halves,
in 7-8 of 8 years, every leave-one-year-out slope < 0. Near misses: lean hogs calendar z -3.5 (4 of 8 years), corn/wheat z -2.9 (8 of 8 years). Every
inter-commodity spread (Brent-WTI, metals ratios, crush, grain ratios, Treasury curve, EUR/CHF, S&P/Nasdaq) has |z| <= 2.9; the same-day crack-type and
listed crack contracts show nothing (GZ listed has VR(20) 0.14 -- noisy marked settlements -- but no tradable slope). Of 45, 33 have b20 < 0: calendar spreads
lean toward reverting to their trailing mean, weakly.
Next, as pre-registered: the confirmatory 2006-10..2009-12 run for the three passers (z <= -2), then costs. Supplementary (DEVIATION, logged before running):
the 14 empty spreads are re-run with leg 2 = the next contract that traded the previous session, and a 126-session history/window for codes whose contracts
live fewer than 252 sessions; reported separately and held to the same rule.

## 2026-10-25 — CORRECTION (v2 deadlines) and RESULT: futures sweep after the correction; no futures spread survives confirmation
Defect found by checking the cocoa pass: the contract table's `ltd` equals first notice only where the vendor supplies a first-notice date (cocoa 54% of
contracts, coffee 61%, OJ 67%; 17 cocoa and 16 coffee contracts in 2009-18 lack one), otherwise it is the LAST TRADE date, ~2-4 weeks later for
physically delivered softs, grains, metals and Treasuries. The "26 sessions to deadline" rule then let windows and outcomes run into the delivery period
(thin, delivery-driven, not a speculator's trade). Fix (v2, applied to every spread and period): deadline = first notice, or last trade minus the code's
median (last trade - first notice) gap where first notice is missing. v1 outputs kept as *_v1.
* 2010-17 (v2): PASS OJ calendar (z -4.3) and soybean-oil calendar (z -4.0), unchanged (few missing dates); cocoa calendar falls from z -4.2 to -2.9 (fails).
* Confirmation 2006-10..2009-12 (v2), z <= -2 required: cocoa -0.36 (z -1.8), OJ -0.14 (z -1.1), soybean oil +0.18 (z +1.8). NONE confirmed. (v1 had cocoa at
  -1.28, z -4.5: delivery-period contamination.)
* Supplementary (liquid next contract; 126-session window for quarterly financial contracts; 15 spreads): no pass. ES calendar b20 +0.32 (z +4.3, deviations
  CONTINUE: carry) with VR(5) z -10 (noisy deferred settlements); ARE has no eligible dates.
* Equities (B1, B2; `experiments/hjalmar/equity_twins.py`, `results/20261025_sweep/equity_twins.txt`): two twin pairs in the S&P-member pull (2002-12: Comcast
  89525/89565; 2004-12: News Corp 90441/90442 -- identities inferred from the start dates) and SPY vs the sector basket all show strong negative day-to-day
  autocorrelation (VR(5) 0.28-0.59, z -3.9 to -4.5) but zero slope with a next-day fill (b5 z -0.1 to +0.8): closing-price noise. A one-day reversal rule
  grosses +7-8 bp/day at the SAME close (not executable) and +1-3 bp at the next close, against 11-14 bp round-trip quoted cost. Not tradable at daily
  closes; intraday or passive execution would be a different (untestable here) question.

## 2026-10-25 — PRE-REGISTRATION: a diversified calendar-spread book (written before running; the idea came from seeing 33 of 45 negative slopes in 2010-17)
Hypothesis: calendar spreads revert weakly toward their trailing mean, each too weakly to detect alone. Test on 2006-10..2009-12 only (never used to form the
idea): every calendar spread from the main list with >= 200 eligible dates there, v2 deadlines; statistic = the mean of their b20; null = the mean of
independent sign-flip surrogates (z = (mean b20 - mean null) / sd of the surrogate mean). Confirmed only if z <= -2. Economic check (reported either way, on
2010-17): per spread, the 20-session give-back of a 1-sd deviation (-b20 x median trailing sd, price units) against a round-trip cost of 2 ticks per leg,
ticks inferred from the data (the smallest frequent settlement increment). The book is worth building only if the hypothesis is confirmed AND the median
spread's give-back exceeds its cost.

## 2026-10-25 — RESULT: diversified calendar book (`experiments/hjalmar/calendar_book.py`, `results/20261025_sweep/calendar_book.txt`)
A first run gave NaN (three metals calendars have undefined slopes; NaN propagated into the mean, so its "not confirmed" was not a result); re-run with
spreads whose statistic is defined (35). Confirmatory 2006-10..2009-12: mean b20 -0.094 against a martingale-null mean of -0.029 (the trailing-centre slope
is biased negative even on a martingale), sd of the surrogate mean 0.032, z -2.04, 24 of 35 negative: CONFIRMED, at the bar. The excess (-0.065 per 20
sessions) is reversion with a half-life of roughly 200 sessions.
Cost check 2010-17: the 20-session give-back of a 1-sd deviation is a median 0.14 of a 2-ticks-per-leg round trip (3 of 36 above 1: cotton 1.5, OJ 1.8, hogs
2.8; these use in-sample per-spread slopes, which overstate). Even at a best-case 1 tick per round trip for a listed spread, the median is ~0.6.
Per the rule: real, slow, and too small to pay for its trades -- not worth building.

## 2026-10-25 — RESULT: design map on a true OU (`experiments/hjalmar/design_map.py`, `results/20261025_sweep/design_map.txt`; 60 paths per cell)
P&L per 1000 sessions in units of s, window 252, hold <= 20:
* The posterior point policy earns 77-98% of the oracle at c/(sqrt2 s) = 0.01 (half-life 5: 73.3 vs 74.9; 20: 20.3 vs 21.8; 80: 4.0 vs 5.2): when reversion
  is real, estimation costs little.
* The band gate shuts at half-life >= 20 (0-3 trades) and earns less than the point policy everywhere except half-life 5 at c/(sqrt2 s) = 1 (+4.4 vs +2.3).
  Its only other use is abstaining where everything loses (c/(sqrt2 s) = 1, half-life >= 10).
* Bertram's point rule beats z = 2 by 2-3x at low cost and half-life <= 20; z = 2 wins only at c/(sqrt2 s) = 1, half-life 5.
* With the 20-session cap even the ORACLE loses once c/(sqrt2 s) >= 0.3 and half-life >= 40 (-1.8, -4.4), or c/(sqrt2 s) = 1 and half-life >= 10.
Reading: the setup earns where a spread's traded price reverts with a half-life under ~20 sessions and costs below ~0.3 of sqrt2 s; within that region the
MCMC adds little over its own posterior median, and the gate subtracts. No asset found tonight sits in that region with real (tradable) reversion.

## 2026-10-25 — PRE-REGISTRATION: peer-stock pairs (Gatev-style), equity development 2001-2012 (written before running)
Existing CRSP pull (S&P 500 members, point-in-time GICS). Every January and July from 2002-01 to 2012-07: formation = previous 252 trading days; candidates =
pairs in the same GICS industry group (ggroup), both members on the formation end date with complete returns; each stock's cumulative total-return index
normalised to 1 at formation start; the 20 pairs with the smallest sum of squared index differences. Trading = next 126 days (truncated at 2012-12-31).
Spread = log index A - log index B. (a) Feasible slope as the sweep: next-20-day change (fill t+1) on the deviation from the FORMATION mean in formation-sd
units, pooled over pairs and periods; null = sign-flipped spread increments (one coin per date shared across pairs), 200 surrogates. (b) Gatev rule with a
one-day wait: open when |deviation| >= 2 formation sd (fill next close), close at the first close with the deviation crossing zero or at the period end;
gross and net return per trade, cost = both legs' quoted spread at entry plus at exit. Tradable only if (a) z <= -3 AND the mean net return per trade > 0
with t >= 2 (trades clustered by period). Delisted stocks: the pair closes at the last available price (delisting returns not applied; stated).

## 2026-10-25 — RESULT: peer-stock pairs (`experiments/hjalmar/equity_pairs.py`, `results/20261025_sweep/equity_pairs.txt`)
437 pair-periods (20 closest same-industry-group pairs per half-year, 2002-2012). (a) Slope of the next-20-day spread change on the deviation from the formation
mean -0.006 against a martingale null of -0.005 (sd 0.025): z 0.0. (b) Gatev rule with a one-day wait: 593 trades, gross -8 bp, quoted cost 26 bp, net -34 bp
per trade, per-period t -1.0 over 22 periods; positive years 2003-04 and 2008-09, negative otherwise. Not tradable; consistent with the literature's finding that
pairs profits disappeared after the 1990s.

## 2026-10-25 — Sweep summary and the one data request left
At DAILY frequency no spread class in the available data has tradable reversion: fixed-delivery futures of every kind (59 spreads; calendar spreads revert as a
group with a ~200-session half-life, far too small for costs), stock-vs-sector residuals (2026-10-22), peer pairs, twin share classes and SPY-vs-basket (both
closing-price noise). Prepared, NOT run (needs Hjalmar's WRDS login and Duo approval): `src/ouspread/data/wrds_twins.sql`, every US dual-class company (permco
with >= 2 common-share permnos) and same-index ETF pairs, 2000-2024, for the twin test at scale (the S&P-member pull holds only two twin pairs). Run with
`from ouspread.data.equity import pull; pull("hjalmarlev", sql="wrds_twins.sql", out=RAW_DIR / "twins")`. Equity split unchanged (development 2001-2012).

## 2026-10-25 — PRE-REGISTRATION: OU-likelihood baskets (Zhang, Leung & Aravkin 2018, arXiv 1803.06460) on our futures, with an MCMC version
Hjalmar's hypothesis: the centre is easier to estimate if the spread is BUILT to be OU (weights chosen to maximise the OU likelihood), because a fast,
tight basket has a large kappa T. Groups: energy (CL, RB x42, HO x42, Brent; $/bbl) and grains (ZC, ZW, KE, ZS; cents/bu). Each leg its own held fixed
contract (>= 47 sessions to deadline, v2 deadlines, >= 252 prior settlements, traded the previous session), held through formation and trading.
Every 21 sessions in 2010-17: formation = trailing 252 sessions; trading = next 21 sessions on the same contracts.
 MLE (the paper's core, no sparsity term): weights w with |w|_1 = 1 minimising the OU (AR(1)) negative log-likelihood of x = P w; centre theta and speed by MLE.
 MCMC: random-walk Metropolis on v (w = v / |v|_1) with target exp(-NLL(w)) x N(0, I) prior on v; per draw the MLE (theta, kappa); 2000 draws after 1000 warm-up.
 The point basket is the posterior-median-likelihood draw; the gate trades only if 80% of draws agree on the side of theta.
Scores, out of sample (trading windows): (1) reversion: pooled slope of the next-h change (h = min(10, days left)) on x - theta, in formation-sd units;
(2) in-sample vs out-of-sample half-life; (3) P&L of a simple rule: enter at |x - theta| >= 1 formation sd (fill next session), exit at theta or end of
window; cost = 2 ticks per leg per round trip times |w|. Null: the whole pipeline on sign-flipped legs (shared coin), 40 surrogates; z for (1) and (3).
Hypothesis supported only if the out-of-sample slope is negative with z <= -2 AND net P&L > 0 in a group; the MCMC version should be at least as good.
Result (`experiments/hjalmar/ou_basket.py`, `results/20261025_sweep/ou_basket.txt`; 84-87 formation windows per group, 40 null surrogates): NOT supported.
* The weight search makes random walks look OU: median in-sample half-life on sign-flipped legs 32-34 sessions, against 41 / 39 (energy MLE / MCMC) and 27 / 26
  (grains) on the real data -- indistinguishable.
* Out of sample the baskets do not revert toward their fitted centre: 10-session slope +0.031 / +0.004 (energy, null -0.015, z +0.6 / +0.2), -0.001 / -0.019
  (grains, null -0.007, z +0.1 / -0.3).
* Net P&L (formation-sd units, 61-68 trades): energy -55 / -54 (null -23, z -2.5 / -2.7: WORSE than on random walks), grains -7 / -11 (null -4).
* The MCMC version (weights sampled, 80% centre-side gate) changes nothing material: the posterior over weights is confidently wrong in the same way.

## 2026-10-25 — PRE-REGISTRATION: OU baskets, (1) frozen weights on futures, (2) the paper's own stock groups; head-to-head with z-rules (written before running)
Same basket machinery as ou_basket.py (MLE = the paper's core; MCMC = weights sampled, posterior-median-likelihood basket, 80% centre-side gate).
Rules on each 21-session trading window, same exits (at the reference level or window end), same costs:
  OU: enter at |x - theta| >= 1 formation sd, theta = OU MLE centre;  z2: enter at |x - mean| >= 2 formation sd, reference = formation mean;
  zk: z-rules at k in {0.5, 0.75, 1, 1.25, 1.5}; "matched z" = the k whose trade count is closest to the OU rule's.
(1) FUTURES, frozen: weights fitted ONCE on 2006-10..2009-12 (sum of OU NLL over formation windows every 126 sessions) with a variance floor (median
    formation sd of the basket >= 10 x its round-trip cost), then frozen for 2010-17; centre still re-fitted on each 252-session formation window.
    Also the rolling version (refit every 21 sessions) with the same floor. Energy (CL, RB, HO, Brent) and grains (ZC, ZW, KE, ZS).
(2) STOCKS (equity development 2001-2012), the paper's groups available in our CRSP pull: large caps GOOG (from 2004-08), JNJ, NKE, MCD, SBUX; oil XOM, CVX,
    COP, VLO (permnos identified by end-2012 prices; VLO's by price, stated). Legs = dividend-adjusted price indices; cost = quoted spread per leg times |w| x
    price. Rolling refit every 21 sessions (the paper's design) and frozen (fit 2001-2006, trade 2007-2012). Their ETFs, BP and gold miners are not in our pull.
Null for every cell: the pipeline on sign-flipped legs (shared coin), 20 surrogates. Reported: trades, gross, cost, net, net per trade, and the per-window paired
difference OU minus z2 and OU minus matched z (t). Claim "beats simple rules" only if OU minus matched z > 0 with t >= 2 AND larger than on the null.
Result (`experiments/hjalmar/ou_basket2.py`, `results/20261025_sweep/ou_basket2_log.txt`; 16 cells, 20 null surrogates each): the pre-registered claim
"beats simple rules" (OU minus matched z > 0 with t >= 2) holds in NO cell. OU minus the trade-count-matched z-rule: energy frozen +4.7 (t 1.2), grains rolling
+4.6 / +3.2 (t 0.9 / 0.7), large caps frozen +2.7 / +1.7, oil frozen +2.7 / +0.8, the rest -7.1 to +0.8; null sd of that difference 3-6, so all within noise.
Against plain z = 2 the OU rule looks better in 5 cells (best: energy frozen +11.9, t 1.9, OU net +1.9 vs z2 -10.1), but on random walks OU minus z2 is itself
-1 to -4 (it trades more), and matching the trade count removes most of the gap. Net P&L: the only clearly positive cells are oil majors rolling (+2.6 MLE,
+14.3 MCMC, but the matched z-rule earns as much: +9.7 / +13.5) and large caps frozen (+6.0 / +4.4; z2 +8.0 / +5.5).
Defect, stated: in the FROZEN futures cells the weight MCMC never moved (likelihood summed over formation windows is so sharp every proposal was rejected), so
"frozen mcmc" equals "frozen mle" for energy; the rolling and stock MCMC cells did move. VLO's permno is identified by price only.
The one hint for a confirmation: energy with weights frozen from 2006-09 (net +1.9 against z2 -10.1 over 2010-17).

## 2026-10-27 — RESULT (exploratory, requested): risk-adjusted head-to-head (`experiments/hjalmar/ou_risk.py`, `results/20261025_sweep/ou_risk.txt`)
Annualised Sharpe / Sortino of per-window net P&L (21-session windows; Sharpe SE ~0.3-0.4 per cell). OU vs trade-count-matched z: higher Sharpe in 8 of 16
cells, lower in 7, one tie; differences 0.0-0.2, far inside one SE. Per-window volatility of the OU rule equals the matched z-rule's (0.70-1.16 vs 0.70-1.16)
and exceeds z = 2's: no sign of lower risk from smarter entries. Pattern not pre-registered (hypothesis only): with weights refit every 21 sessions the MCMC
version has a higher Sharpe than the MLE version in all 4 groups (energy -0.90 vs -1.23, grains -0.07 vs -0.21, large caps -0.27 vs -0.48, oil +0.40 vs +0.07).

## 2026-11-07 — Moving-centre MCMC in `src/project/online.py`: verified
`PathMCMC`: x_t = mu_t + y_t, y OU (h, s), mu a random walk with daily variance q; Metropolis on (h, s, q) with the path integrated out
exactly by a Cholesky pass over its tridiagonal precision (`_forward`, O(T)); today's centre and whole paths drawn given theta. Same model
as `ouspread/models/moving_centre.py` (q = r^2 s^2 / 252). What it took to make it correct:
* Day-by-day Gibbs updates of mu_t never converged (R-hat 1.1-1.5 at 40k sweeps): q and the path are too tightly coupled. Collapsing the path fixed that.
* The posterior has a sheet at "the OU part vanishes" (sigma_d -> 0, q -> total daily variance, h unidentified): it holds most of the long
  half-life tail (h 90% point 341 vs 262 when the grid cut sigma_d at e^-2). In (log sigma_d, log q) the sheet is an endless funnel; random-walk
  Metropolis there gave ESS 25-700 per 160k evaluations and biased quantiles (up to 0.3 in log), with or without wide steps, a log-s
  parameterisation, a half-life Gibbs step or independence proposals. Sampling (log h, log V, w), V = sigma_d^2 + q (pinned by the data) and
  w = q / V in (0, 1) (share of each day's move that is permanent), turns the funnel into a bounded strip: ESS 400-3800 per 20k iterations of
  16 chains (4-5 s for T = 750). Box at 5 prior sds (beyond it the Cholesky loses precision: at q ~ 1e-200 a chain accepted a garbage likelihood).
* Checks (tests/test_online.py, all pass): `_forward` equals the dense multivariate-normal log-likelihood and the exact filtered centre to 1e-8;
  path draws match the exact conditional; log-likelihood differences match the October Kalman code to < 1e-3; GridOU's closed form matches direct
  quadrature over mu; MCMC quantiles match the exact grid (long runs: every 5-95% quantile of h, s, q within Monte Carlo noise, 4 test paths).
* Simulation-based calibration (`scripts/09_check_sampler.py`, 500 datasets from the prior, T = 300): rank histograms uniform for h, s, q, w,
  today's centre mu_T and mu_150 (chi-square p 0.12 / 0.996 / 0.17 / 0.050 / 0.32 / 0.063; tail shares 4.4-6.6% vs 5%).

## 2026-11-07 — PRE-REGISTRATION: what matters when trading Bertram bands with real money (simulation E1-E4; development data R1-R3)
Written before any of it was run. Simulation units: s = 1 at the start. Engine (`src/project/simtrade.py`): one bundle; decide at the close of
day t with estimates from data up to t; fill at the close of t + 1 ("next close") unless stated; cost c per round trip, half at each fill; long
when x <= centre - h, short when x >= centre + h; exit at the opposite band frozen at entry, a stop 3 s-hat beyond the entry band, no time cap;
h = Bertram's max-Sharpe band with rf = c (depends on s and c only). Sharpe = annualised mean / sd of daily P&L including flat days, median
over paths; differences are paired across paths with SEs.
E1 execution and holding, constant OU: half-lives 5 / 10 / 20 / 40 / 80, c/s 0.02 / 0.1 / 0.3, 100 paths, 2500 days, trading days 500-2499;
   estimators: oracle, 252-day window posterior medians (OnlineOU; no entry when under half the draws revert), 504-day window. One change at
   a time from the base: same-close fills; time cap 20; exit at the centre; Bertram's max-return band; exits that move with the estimates.
E2 moving centre, half-life 20: worlds fixed / drift sqrt(q) 0.03 / drift 0.1 / jumps +-2 s every 300 days on average / random walk (no
   reversion); policies oracle, z = 2 on 252 days (exit at the mean), 252-day window plug-in, PathMCMC plug-in (500-day window, theta refit
   every 20 days, centre filtered daily), PathMCMC gate p0 0.8 / 0.9 (plug-in signal AND posterior P(beyond the band) >= p0); c/s 0.1 and 0.02.
   Also: RMSE and 90% coverage of each filtered centre. Reading rule: the gate helps only if its paired Sharpe difference vs the PathMCMC
   plug-in is > +2 SE in some world without being < -2 SE in the fixed world.
E3 reversion dies: OU half-life 10 for days 0-1499, then a random walk with the same daily shock sd; control = OU throughout; trading days
   500-2999; c/s 0.1. Policies: window plug-in; PathMCMC plug-in and gate 0.8; kill switches on the window plug-in: K1 stand aside while the
   window posterior P(h > 60) > 0.5; K2 stand aside while the last 10 shadow trades net < 0; K3 stop for good once the drawdown exceeds twice
   the annualised P&L sd of the first 252 trading days. Scores: control Sharpe (cost of false alarms), P&L after day 1500, days to stand aside.
E4 what to expect live, from E1's window cells (next close): probability of a losing year, max drawdown in annual P&L sds, years to t = 2.
R  development data only (2010-17; contract histories from 2005; the panel is cut at 2017-12-31 on load), both cracks, c = $0.05/bbl:
   R1 slope of the next-20-session change on the deviation from the contract's trailing 252-session mean (pooled; block bootstrap by
   contract) against the martingale value 0; R2 PathMCMC posteriors (h, s, w) at month-ends on the held contract; R3 the E2 policies on the
   held contract, next-session fills, forced exit 5 sessions before the deadline. Reading rule: the earlier conclusion (no tradable reversion)
   stands unless a policy has t > 2 in both cracks.

## 2026-11-07 — RESULT E1 + E4: execution and holding on a true OU (`scripts/10_execution_map.py`, `results/extension/tables/execution_*.csv`, `live_expectations.csv`)
Run as pre-registered. Sharpe of daily P&L, median over 100 paths, c/s = 0.1; base = 504-day window posterior, next-close fill, opposite band, stop, no cap:
half-life 5 / 10 / 20 / 40 / 80: base 2.29 / 1.81 / 1.29 / 0.88 / 0.54; oracle 2.33 / 1.87 / 1.40 / 0.99 / 0.71; 252-day window 2.24 / 1.76 / 1.21 / 0.81 / 0.46.
* 20-session cap: 2.26 / 1.73 / 1.14 / 0.61 / 0.05 (paired z -6 to -41 across all cells): it destroys the strategy at slow reversion.
* Same-close fill (not executable): +20% Sharpe at half-life 5, +8-10% at 10, +4-7% at 20, ~0 beyond -- the price of a one-day delay.
* Exit at the centre: +13% at half-life 5, +9% at 10, neutral at 40-80. Max-return band and moving exits: no effect (|z| <= 3.8, mostly < 2).
* Share of oracle P&L: 504-day window 93-99% (h <= 20), 87-89% (40), 69-77% (80); 252-day window 86-97%, 75-79%, 43-66%.
* E4 (504-day window, c/s 0.1): losing years 0 / 0 / 1 / 9 / 22%; median max drawdown 0.49 / 0.62 / 0.82 / 1.11 / 1.45 annual P&L sds (90th pct
  0.58-1.96); years to t = 2 at the median Sharpe 0.8 / 1.2 / 2.4 / 5.2 / 13.6; trades 12 / 7.5 / 4.5 / 2.5 / 1.6 per year.

## 2026-11-07 — RESULT E2: moving centre and the posterior gate (`scripts/11_moving_centre_trading.py`, `results/extension/tables/moving_centre_trading*.csv`)
Run as pre-registered (the run took 2 h instead of 15 min because the Mac slept between jobs; rerun under `caffeinate` from then on).
Sharpe, c/s = 0.1, fixed / drift .03 / drift .1 / jumps / random walk: oracle 1.34 / 1.38 / 1.04 / 1.21 / --; PathMCMC plug-in 1.32 / 1.24 / 0.69 / 0.67 / -0.08;
window plug-in 1.17 / 1.17 / 0.61 / 0.54 / -0.07; z = 2 1.13 / 1.18 / 0.58 / 0.54 / -0.11; gate 0.8 1.18 / 1.09 / 0.51 / 0.41 / -0.28; gate 0.9 0.91 / 0.78 / 0.35 / 0.29 / -0.25.
* Reading rule: the gate does NOT help. Paired vs the PathMCMC plug-in it loses 4-15 SE in every reverting world (c/s 0.1 and 0.02).
* The PathMCMC plug-in beats the 252-day window by 2.2-7.1 SE and z = 2 by 1.6-5.4 SE in the reverting worlds; in the fixed world mostly via its longer
  window (E1: 504 vs 252 days is worth ~0.08 Sharpe at half-life 20). Centre RMSE (s units) path vs window: 0.49 vs 0.48 (fixed), 0.77 vs 0.85 (drift .1), 0.81 vs 0.90 (jumps).
* Random walk: the gate is an abstention switch (0.1 vs 1.7 trades a year; P&L -0.05 vs -0.35 s a year; 28% vs 64% of paths losing).
* Where the centre moves, feasible policies earn ~50-60% of the oracle's P&L. Filtered-centre 90% coverage 0.97-0.99 (conservative; sd 0.85 s in the fixed world).

## 2026-11-07 — RESULT E3: reversion dies (`scripts/12_reversion_dies.py`, `results/extension/tables/reversion_dies*.csv`)
Run as pre-registered (half-life 10, c/s 0.1, 100 paths per world). Control (OU throughout): window plug-in Sharpe 1.72; K1/K2/K3 identical
(no false alarms; K1 fired briefly on 1 path); PathMCMC plug-in 1.79; gate 0.8 1.84 with 8% less P&L (53.0 vs 57.5 s over the last 1500 days); oracle 1.86.
Break (random walk from day 1500), P&L over the 1500 days after, s units (the 1000 days before earn ~36): window plug-in -3.35 (SE 1.46); K1 -3.02
(first aside after 161 days, but resumes: aside 30% of days); K2 -1.93 (570 days; 24% of paths never); K3 -0.94 (634 days; 18% never);
PathMCMC plug-in -2.22; PathMCMC gate 0.8 -0.05 (SE 0.61); oracle +0.10.
* A dead spread bleeds slowly (costs, stop-outs) rather than crashing. Simple switches react in 160-630 days. The moving-centre gate is the best
  switch: ~zero loss after the break. With E2 (half-life 20, where it cost Sharpe): the gate is insurance, not alpha.

## 2026-11-07 — RESULT R1-R3: development data 2010-17 (`scripts/13_dev_crack.py`, `results/extension/tables/dev_r*.csv`); panel cut at 2017-12-31 on load
* R1 slope of the next-20-session change on the deviation from the contract's trailing 252-session mean (trailing-sd units; block bootstrap by
  contract): gasoline +0.001 (SE 0.088, 96 contracts), distillate +0.142 (0.079, 94). OU around that mean: -0.50 / -0.29 / -0.16 at half-life
  20 / 40 / 80. Half-life <= 40 rejected by 3.3 SE (gasoline) / 5.5 SE (distillate); 80 by 1.8 / 3.8 SE. No reversion (distillate leans to continuation).
* R2 PathMCMC at 96 month-ends (500-session windows), medians: half-life 81 (10-90%: 11-834) gasoline, 216 (18-1222) distillate; P(h < 20) 0.20 / 0.11;
  permanent share w 0.38 / 0.57 (simulated: fixed-centre OU 0.03, centre drifting 0.1 s/day 0.15, random walk 0.64); today's centre sd 1.6 / 1.7 s;
  cost/s 0.026 / 0.020. The constant-centre 252-day posterior on the same windows: half-life 33 / 40, P(no reversion) 0.06 / 0.07 -- falsely confident.
* R3 backtest, $/bbl per bundle net of $0.05, both cracks: z = 2 -59.1 (t -1.26); window plug-in -69.0 (t -1.28); PathMCMC plug-in -52.0 (t -0.97);
  gate 0.8 -18.2 (t -1.11, 29 trades); gate 0.9 +5.1 (t +0.66, 8 trades). Reading rule: nothing has t > 2 in both cracks; the October conclusion stands.

## 2026-11-07 — RESULT: stage 8 rerun with the fixed sampler (`scripts/08_moving_centre.py`)
Max R-hat 1.004-1.016 in 5 of 6 cells (was up to 2.58); one jump-world path 1.145 (ESS 132). Centre-path 90% coverage 0.90-0.995; band width
1.1-1.4 s (fixed centre), 2.6-3.7 s (moving). The 2026-11-06 numbers stand; their convergence caveat is resolved except for jumps (misspecified).

## 2026-11-07 — PRE-REGISTRATION: a selective pairs book (low permanent share w, news filter, short holding), written before running
Hypothesis from tonight's EDA (`experiments/eda_etf_pairs`, exploratory): pairs whose moving-centre posterior puts little of each day's move
into the permanent part (low w) revert out of sample; jump-driven stretches do not. Requested by Hjalmar ("1+ Sharpe if implemented
correctly; if not, report and understand why"). Known exposure: the EDA looked at 11 large-cap stock pairs and EWA/EWC over 2006-2026
(free data); those 11 stock pairs are excluded from U1's books; the EDA saw no w effect in 2013-19 and a strong one in 2020-26.
U1 (primary) S&P 500 stocks, CRSP pull, DEVELOPMENT 2001-2012 ONLY (equity protocol 2026-10-22; data cut at 2012-12-31 on load).
  Formations every January and July, 2003-01 .. 2012-07 (20); formation = previous 504 sessions; trading = next 126 sessions (cut at 2012-12-31).
  Candidates: point-in-time S&P members with a point-in-time GICS industry group (ggroup), price >= $5 on the formation date, no missing
  return in the formation window; pairs within the same ggroup. Prices = CRSP total-return indices (ret); a delisting adds dlret on the
  last day (missing dlret: -30% for codes 500-599, else 0) and closes any open position there.
  Pre-filter: the 60 pairs with the smallest sum of squared differences of formation-normalised indices (Gatev distance), excluding the 11 EDA pairs.
  Spread = log index Y - beta log index X, beta = formation OLS (frozen). PathMCMC on the 504 formation sessions (prior from the window,
  16 chains, 1500 warm-up + 3000 iterations): posterior median w and half-life.
  Books: LOW-W = the 30 candidates with w at or below the candidates' median (primary); HIGH-W = the other 30; ALL = all 60.
U2 (second universe, new to us) 21 iShares MSCI country ETFs that existed by 2003 plus SPY (free daily data, all still listed), every pair a
  candidate, same pipeline, formations every January and July from 2005-01 to 2026-07 (walk-forward, nothing fitted on later data).
  Costs stated: one quoted spread per leg per round trip, 5 bp for SPY EWJ EWZ EWG EWU EWC EWA EWY EWT EWH EWW, 15 bp for the rest.
Rule (all books, both universes): z = (spread - mean of last 60) / sd of last 60 (data up to the close of t). Enter when |z| >= 1.5 unless
  the news filter fires (in the last 5 sessions the largest one-day spread move exceeds 3 formation daily-change sds and is at least half of
  the 5-session move, same sign); fill at the next close. Exit decision when z crosses 0, after 20 sessions held, or |z| >= 4; fill at the
  next close. Close everything at the period end. One position per pair; $1 long / $beta short (or the reverse); P&L per unit of gross notional.
  U1 costs: half the CRSP closing quoted spread of each leg at each fill (missing quote: the leg's median of the prior 20 days, else 10 bp).
  Book return = equal committed capital per pair (idle pairs earn 0); daily, net and gross.
Reading rules: (1) w hypothesis supported if LOW-W minus HIGH-W net Sharpe > 2 SE (monthly block bootstrap) in U1; (2) worth a validation run
  if LOW-W's net Sharpe >= 0.5 with t >= 2 over 2003-12 in U1 (the hoped-for 1+ is reported against this). U2 is read the same way, by period.
  Variants, reported as diagnostics and never substituted for the primary: no news filter; 10-session time stop; VIX scaling (position x
  min(VIX/20, 2)); Bertram band on the window posterior instead of z.

## 2026-11-07 — RESULT: selective pairs book (`experiments/selective_pairs/`; pre-registered above); 2013+ equity data untouched
U1 S&P 500 same-industry pairs, CRSP 2003-2012 (20 formations x 60 pairs, survivorship-free, quoted-spread costs), primary rule:
  LOW-W net Sharpe 0.20 (t 0.63; gross 0.52; +5.2 bp net per trade, 8.6 bp cost), HIGH-W 0.16, ALL 0.23. LOW minus HIGH +0.04 (SE 0.45).
  Reading rules: (1) w hypothesis NOT supported in U1; (2) LOW-W net Sharpe < 0.5: NOT worth a validation run, so 2013-17 stays closed.
  Variants (diagnostic): no news filter LOW 0.33 / HIGH 0.41 / ALL 0.46 (the filter hurt); hold 10 negative (-0.22 / -0.07); VIX scaling
  0.12 / 0.19; Bertram band on the window posterior LOW 0.40 / HIGH -0.12 (difference +0.53, SE 0.39).
U2 country ETFs 2005-2026 (44 formations, stated costs): LOW-W net Sharpe 0.26 (t 1.21; gross 0.67), HIGH-W -0.03, ALL 0.13; LOW minus
  HIGH +0.29 (SE 0.15, 1.9 SE: just short of the 2-SE rule) and positive in every variant (+0.14 to +0.29). Best net Sharpe anywhere 0.31.
Diagnostics (exploratory): no clean VIX dependence in stock pairs; ETF LOW-W earns most at VIX > 30 (Sharpe 0.57, 447 days); U1 and U2 books
  correlate 0.15, combined Sharpe 0.18 (2005-12). Exploratory 500-stock industry-relative 5-day reversal (one-day wait, quoted spreads,
  2003-12): gross Sharpe 0.54, net -0.01 (vol-scaled: gross 0.56, net -0.58); +19% in 2008, net Sharpe -0.47 when VIX < 20.
Reading: daily-close mean reversion in these instruments has a gross Sharpe ceiling of ~0.5-0.85 and costs take 60-100% of it; the hoped-for
  1+ is not reachable this way. The permanent share w is a modest selection signal in ETF pairs (avoiding high-w pairs avoids the losers) and
  none in stock pairs. The news filter and short holding hurt in both universes.

## 2026-11-08 — Precision of the selective-pairs result: the test cannot distinguish 0 from 0.5 (Hjalmar: "Sharpe above 0.5 is reasonably strong")
Correct: 0.5 was the pre-registered bar, and the earlier "does not reach 1" framing understated the uncertainty. `experiments/selective_pairs/{stats,diversification}.py`.
* Monthly block-bootstrap 95% intervals: stocks LOW-W 0.20 [-0.33, 0.76]; ETFs LOW-W 0.26 [-0.05, 0.58]; best of 36 cells 0.46 [-0.09, 1.01].
  Every interval with a positive estimate contains BOTH 0 and 0.5, so the data cannot confirm or refute a 0.5 edge. The ETF block SE
  (0.163) is SMALLER than the asymptotic (0.221) -- the book's daily returns are mildly negatively autocorrelated -- putting it 1.6 SE from 0.
* Years of data for t = 2: true Sharpe 1.0 -> 4; 0.5 -> 16; 0.3 -> 44; 0.26 -> 59. (So the 90-day paper window in ~/kalman-pairs-spread,
  SE ~2.0, cannot distinguish a 1.0 strategy from a 0 strategy; it tests the plumbing.)
* DIVERSIFICATION CEILING: average pair-to-pair P&L correlation 0.0197 (stocks) / 0.0657 (ETFs). SR_book = SR_pair sqrt(n / (1 + (n-1) rho)):
  30 pairs 0.20 / 0.26 (as run), 200 pairs 0.29 / 0.31, unlimited 0.33 / 0.32. The 30-pair book is already near its own limit; adding pairs
  is NOT the lever. At 200 pairs the ETF book has only 14 effective independent bets.
* What would reach 0.5: 1.6-1.7x the current per-pair edge, the same multiple in both universes. A trade is gross 14-17 bp against 9-10 bp of
  cost, so paying HALF the spread (passive/limit execution) gives ~1.8x -> projected 200-pair Sharpe 0.53 (stocks) / 0.55 (ETFs); a quarter
  gives 0.65-0.67. Upper bounds: a posted order is not always filled and fills are adversely selected. This is the only lever found that is
  big enough, and it makes the problem a market-making one.
* Causal volatility targeting (scale by the book's own trailing 60-session vol) lifts stocks LOW-W 0.20 -> 0.53 (excluding 2008-09: 0.38 -> 0.71,
  so not a crisis artifact) but does nothing for ETFs (0.26 -> 0.24); selected post-hoc from three scaling choices, median leverage 1.6x (cap 5x).
  Equal-risk scaling (1/pairs-on) hurt. Treat as a hypothesis for a pre-registered test.
* Concentration: ETF LOW-W takes 62% of its total from 2015-16, 13 of 22 years positive. Time in market is fine: ~16 of 30 pairs on, 99.6% of days.
* A first "best of 30" null was WRONG (independent monthly sign flips per cell pretends 36 overlapping views of the same trades are independent,
  making the null far too generous: null median 0.52 > observed 0.46). Corrected version (one sign draw per month per universe, shared across
  cells) is running.

## 2026-11-08 — RESULT: stocks against bonds (`experiments/stock_bond/run.py`), Hjalmar's "naturally opposing forces" idea
Design fixed before running; daily closes 2003-2026, all funds still listed; spreads in LOG prices; walk-forward beta per year, frozen.
First, the sign: with Cov(S,B) < 0, Var(S - beta B) = Var(S) + beta^2 Var(B) - 2 beta Cov is LARGER than either leg, so a long-short spread in
negatively correlated assets is a leveraged directional bet, not a hedge. The hedge for negative correlation is to hold BOTH long.
* A. The correlation is not stable. SPY/TLT rolling 252-session return correlation: -0.10 (2003-07), -0.53 (2008-12), -0.36 (2013-19),
  -0.34 (2020-21), +0.02 (2022-23), +0.12 (2024-26); range -0.77 to +0.32, positive in 21% of windows. Same flip for QQQ/IWM/EFA vs TLT.
* B. The hedge ratio is the real "scaling problem with time", and no transformation fixes it: OLS beta on log levels for SPY/TLT ranges
  -1.95 to +1.21 (median 0.20, range 15x the median); IWM/TLT and EFA/TLT have median beta ~0.02 and -0.01, i.e. no relationship, so the
  "spread" is just the stock leg. Contrast SPY/QQQ (genuinely related): beta 0.50-1.05, range 0.71x median.
* C. No stock-bond spread reverts beyond its random-walk control: excess 5-session slope |t| <= 1.63 for every pair (SPY/EFA is +1.71, i.e.
  LESS reverting than a random walk). A causal volatility-matched beta gives the same (t -0.41 SPY/TLT, +0.02 SPY/IEF). Permanent share w
  0.17-0.41 against ~0.03 for a true OU; posterior half-lives 29-138 sessions. Trading nets ~0 (-0.028 to +0.021 per year, log units).
* D. There IS short-horizon cross-asset reversal: stock-minus-bond relative strength reverses at 1 session (t -7.2 / -8.4 / -6.2 for
  SPY-TLT / SPY-IEF / QQQ-TLT) and 5 sessions (t -3.6 / -3.1 / -3.1), and not at all at 20-60 sessions. Same shape as the sector-ETF reversal:
  real, but at the horizon where the bid-ask spread takes it.
* E. Where the idea does pay. Volatility-balanced LONG BOTH (causal 252-session vol weights): Sharpe 0.84 (SPY+TLT) and 0.97 (SPY+IEF),
  against 0.25 / 0.10 for the same pair traded as a spread and 0.65 for SPY alone. Best Sharpe of anything tested in this whole sweep --
  and it comes from Hjalmar's observation, harvested as diversification rather than as a trade.
  Honest caveats: not market-neutral (equity + duration risk, and a falling-rate tailwind over most of 2003-2026); 2022-23 Sharpe -0.45 /
  -0.28 (-6.4% / -2.7% per year) exactly when the correlation turned positive; 5 of 6 sub-periods 0.73-1.50 and it beats SPY alone in 4 of 6.
Reading: the negative stock-bond correlation is valuable and the user's intuition is right, but it is a portfolio-construction edge (it pays
you for not having to predict anything), not a mean-reverting spread. A spread trade needs a STABLE relationship, which these two do not have.

## 2026-11-08 — RESULT: corrected multiple-testing null for the selective pairs book (`experiments/selective_pairs/null_best.py`)
36 cells looked at (5 variants x 3 books x 2 universes, plus the 6 volatility-targeted books). Best cell: stocks LOW-W with volatility
targeting, 0.529. Null = monthly sign flips with ONE draw per month per universe, shared across cells, so the cells stay as correlated as
they really are (different views of the same trades).
* Correct null: median best-of-36 = 0.383, 95th percentile 0.776, p = 0.249. The best number we found is NOT significant once the search is
  counted; with no edge at all, searching 36 views of this data typically produces a best cell near 0.38 and exceeds 0.53 a quarter of the time.
* The earlier independent-flip null (median 0.541, p = 0.538) was too generous, as suspected.
Methodological note worth keeping: a hand-picked best-of-many pairs backtest should be read against a ~0.4 (up to ~0.8) no-edge baseline.
This is the quantitative reason the ~/kalman-pairs-spread book's 1.5-2.5 per-pair backtest Sharpes, chosen on 2015-21 data, were suspicious.

## 2026-11-08 — RESULT: negatively correlated assets (`experiments/negative_corr/run.py`), Hjalmar's "find negative correlation" idea
30 liquid multi-asset ETFs (equity, bond, commodity, currency), 2008-2026, walk-forward: formation 252 sessions, select the 10 most
negative / 10 most positive / 10 random pairs, freeze, then measure the next 126 sessions. Maths first: with Cov < 0 the LOW-variance
combination is the SUM, not the difference, so negative correlation argues for holding both, and a spread is a leveraged directional bet.
* **CORRELATION PERSISTS, UNLIKE REVERSION.** Over 16,446 pair-periods: out-of-sample correlation = 0.025 + 0.874 x formation correlation,
  R2 = 0.75. The most-negative selection goes -0.571 (formation) -> -0.478 (realised) and stays negative in 95.5% of cases. This is the
  sharpest contrast in the whole sweep: every reversion signal tested died out of sample; correlation is genuinely predictable.
* Risk cancellation is real: diversification ratio (portfolio vol / weighted average leg vol) 0.506 for NEG, 0.975 for POS, 0.781 for RAND.
* Long-both, volatility-balanced, weights frozen: NEG Sharpe 0.98 at 5.5% vol (net 4.5%/yr); POS 1.02 at 15.5% vol (net 10.8%); RAND 0.76 at
  11.1%. So selecting NEGATIVE correlation does NOT beat selecting POSITIVE correlation on Sharpe -- it delivers a similar Sharpe at a third
  of the volatility (and POS is mostly equity-equity pairs riding 2009-21). NEG clearly beats RAND.
* THE SPREAD VERSION FAILS as the sign argument predicts: the sum combination's 5-session slope -0.186 vs a random-walk control -0.183,
  excess -0.003 (t -0.47); and trading NEG pairs as a long-short spread gives Sharpe -0.191 (POS +0.120).
* Screen composition: bond-equity 31%, currency-equity 29%, currency-currency 16%, commodity-currency 12%, bond-currency 11%. The
  currency-currency pairs (UUP against FXE) are mechanical mirrors and nearly cash when held together. Excluding them the result holds:
  319 pair-periods, -0.525 -> -0.414, 95% still negative, diversification ratio 0.550, Sharpe 1.01 at 6.2% vol.
* Whole-universe book, inverse volatility over all 30 assets, frozen each period: Sharpe 0.72, 4.5%/yr at 6.2% vol, worst year -8.1%,
  worst drawdown 21.7%. Against 60/40 SPY+IEF: 0.77, 8.8% at 11.4%, worst year -17.5%, drawdown 35.8%. Against SPY: 0.64, 12.6% at 19.8%,
  worst year -41.2%, drawdown 68.0%. By period, risk parity / 60-40 / SPY: 0.51/0.41/0.18 (2008-12), 1.08/1.38/1.17 (2013-19),
  0.71/1.10/0.96 (2020-21), 0.05/-0.01/0.19 (2022-23), 1.57/1.22/1.19 (2024-26).
Reading: the idea is right and it is the only thing in this sweep that replicates out of sample -- but it is BETA, not alpha. These are
long-only portfolios carrying market and duration risk, helped by a bond bull market through 2021, and all three books went to ~0 in 2022-23
when inflation turned correlations positive. It is the right way to HOLD assets, not an edge over the market, and nobody pays a fee for it.
The honest frontier remains: alpha at daily frequency needs passive execution (see 2026-11-08 precision entry).

## 2026-11-08 — RESULT: MCMC posterior screen, "which assets is this method for?" (`experiments/mcmc_screen/`)
Hjalmar: still exploratory, wants the optimal assets for the Bertram + MCMC method. Two parts.
A. CONSOLIDATION (`consolidate.py`): every moving-centre posterior fitted in this project, 4,926 formation-window fits, ranked by
   the design map's joint condition (posterior half-life <= 20 sessions AND permanent share w <= 0.15). Simulation reference:
   a true fixed-centre OU gives w ~ 0.03, a random walk w ~ 0.64 with half-life ~270.
   | instrument | hl median | w median | both conditions | fits |
   | same-index ETF twins | 1.0 | 0.004 | 95% | 86 |
   | S&P 500 same-industry stock pairs | 18.8 | 0.037 | 44% | 1200 |
   | country ETF pairs | 28.4 | 0.121 | 23% | 2580 |
   | same-class ETF pairs | 7.8 | 0.265 | 19% | 397 |
   | economically linked pairs | 43.3 | 0.183 | 13% | 216 |
   | stock vs bond | 66.1 | 0.293 | 6% | 256 |
   | crack-spread futures | 119.5 | 0.468 | 3% | 191 |
   ANSWER: same-industry large-cap stock pairs. w = 0.037 is the simulated value for a GENUINE fixed-centre OU and the half-life sits
   just inside the design map. Twins score better on OU-likeness but their half-life is 1 session. Crack futures at w 0.47 are nearly
   random walks -- the same verdict October reached by a different route. The moving-centre model earns its keep on same-class ETF pairs:
   shortest half-life in the table (7.8, 59% under 20) so a plain OU fit would rank them top, but w = 0.265 vetoes them, and they were
   indeed the worst performers in the first screen (-0.36 book Sharpe).
B. PROSPECTIVE SCREEN (`screen.py`, `analyze.py`): all 435 pairs of 30 liquid ETFs x 2009-2026 = 7,746 pair-years, volatility-matched
   hedge ratio frozen per year (the OLS log-level ratio is unusable, DECISIONS 2026-11-08), posterior from 504 formation sessions, then
   the next calendar year out of sample. Absolute net P&L per pair-year (spread units per unit gross notional):
   everything -0.0070 z-rule (t -7.47) / -0.0095 Bertram (t -9.92); half-life <= 20 only -0.0044 / -0.0048; w <= 0.15 only -0.0060 /
   -0.0093; BOTH conditions +0.0008 (t 0.22) / +0.0020 (t 0.49), 241 pair-years, 54% positive.
   * So in multi-asset ETF pairs the posterior screen is a real FILTER -- it moves a reliably losing strategy (t -9.9) to break-even
     (t +0.5) -- but it does not create an edge. The joint condition holds in only 3.1% of these pair-years against 44.2% of CRSP
     same-industry stock pair-years: a 14x difference, and the decisive reason stock pairs are the right instrument.
   * METHODOLOGICAL: the 5-session slope-to-formation-mean test and net P&L DISAGREE. Short half-life predicts reversion by the slope
     test (excess -0.0119, t -4.92) and low w predicts LESS reversion (+0.0125, t +4.97), yet the joint condition gives the best P&L.
     Reason: low w with a long half-life means "nothing is happening", while short half-life with high w means "a fast wiggle on a
     drifting centre" -- detectable by the slope test, untradeable. Do not use the slope test alone as a tradability proxy.
   * SNOOP, not a finding: adding a third condition (top quartile of trade count) to the BOTH group gives +0.0148 (t 2.24) on 88
     pair-years. Chosen after looking; needs its own pre-registered test.
   * Earlier analysis bug, fixed: an initial version scored each pair-year by max(z-rule, Bertram), which turned a negative number into
     a positive one. Rules are now reported separately.

## 2026-11-08 — RESULT: wide stock-pair screen (`experiments/wide_stock_screen/`), DEVELOPMENT 2003-2012 ONLY; 2013-17 still closed
Exploratory, Hjalmar's "find me where it does work". 300 same-industry S&P 500 pairs per formation (5x the earlier 60), point-in-time
membership and GICS, delisting returns, volatility-matched hedge ratio frozen, posterior from 504 formation sessions, 20 formations,
6,000 pair-periods. Rule: z-rule, enter 1.5 sd, exit at the 60-session centre, 4-sd stop, NO time cap, next-close fills, actual CRSP
quoted spread at every fill, costs at 100/50/25% to bracket crossing against posting.
BOOK-LEVEL (the only honest measure; per-trade statistics were biased, see below). Net Sharpe, 10 years:
  all 300 pairs      0.88 (t 2.78) crossing | 1.06 half | 1.15 quarter;  1.32%/yr at 1.6% vol; 1,918 trades/yr
  in-region only     0.77 (t 2.42) | 0.90 | 0.97
  closest 60         0.60 (t 1.90) | 0.74 | 0.81
  per trade: gross 29.2 bp, cost 8.7 bp, net 20.6 bp, mean hold 25.6 sessions, 20.9% force-closed at the window end
  year profile: 9 of 10 positive, worst -0.75% (2007), max drawdown 3.18% against 1.32%/yr
* THE POSTERIOR FILTER DOES NOT HELP WITHIN A GOOD UNIVERSE. Per trade, in-region 19.4 bp vs out-of-region 20.9 bp (win rate 64.7%
  vs 64.5%) -- indistinguishable, slightly worse. It only trades a quarter as much (3,834 vs 15,226 trades), losing diversification,
  so the book falls 0.88 -> 0.77. Correct reading of w and the half-life: they identify WHERE the method belongs (stock pairs 44%
  in-region against crack futures 3%) but do NOT discriminate between pairs inside a suitable universe.
* WHERE 0.88 COMES FROM, against the pre-registered 0.20: no news filter (+0.26 in the earlier run), no 20-session cap (E1 predicted
  this), volatility-matched beta instead of OLS on log levels, and 5x the pairs. All four were chosen AFTER seeing results on this same
  development data, so 0.88 is a tuned in-sample number, not a validated edge.
* CONCENTRATION: 55% of the 10-year return is 2008-09. Excluding them: Sharpe 0.76, 0.75%/yr. Consistent with Nagel -- reversal is paid
  liquidity provision and pays most when liquidity is scarce.
* NON-PRICE STATE AT ENTRY (trade level, cost = half, sub-$1bn names excluded as stale quotes): dollar volume > 2x its 60-day median
  -9.5 bp against +27.7 bp below 0.8x (volume = information = permanent, the Engelberg-Gao-Jagannathan mechanism confirmed on our own
  data); spread vol 20d/252d > 1.4 -192.8 bp against +21.5 bp below 0.7 (and that bucket is 2007-08, so it is the crisis); |z| at entry
  > 2.0 negative against +24.9 bp below 1.7 (deeper divergence = more likely news); posterior half-life <= 10 +30.6 bp against +5.3 bp
  above 40; w <= 0.05 +15.2 bp against +6.3 bp above 0.3. Quoted-spread widening was non-monotone -- the one feature that misbehaved.
* THREE BUGS FOUND AND FIXED IN THIS RUN, each inflating the result; all numbers above are post-fix:
  1. Costs were passed as half-spreads where simtrade.trade expects the full round trip (c/2 charged per fill x 2 fills) -- a factor of
     2 understatement. Verified by hand: a 1% quoted spread per leg must cost 2% of leg-A notional per round trip.
  2. The cost used each window's MEDIAN quoted spread, but 44% of entries occur when the spread is above 1.5x its 60-day median.
  3. simtrade.trade does not force-close at the series end, so positions still open at each window end were dropped from the trade
     list -- exactly the divergences that never converged. Completed trades summed to +40.5 while the book earned +21.4.
     Switched to pairbook.trade_pair (actual quote at each fill, forced close); integrity now checks exactly: book P&L = sum of trades.
DECISION POINT for Hjalmar: the pre-registered spec failed its 0.5 bar; this one clears it on development data with a coherent
mechanism and 9 of 10 positive years. Freezing it and spending 2013-2017 once is now justified. Needs his go-ahead and the pooled
val+test decision (FRAMEWORK section 4) BEFORE the data is opened.

## 2026-11-08 — RESULT: volume INSIDE the moving-centre model (`scripts/14,15,16`, `src/project/online.py`)
Hjalmar: "volume makes sense, we would just need to include it inside the MCMC somehow or filter on it." Done exactly, not as a veto.
MODEL. x_t = mu_t + y_t, y OU(h, s), mu_t = mu_{t-1} + N(0, q_t), log q_t = log q0 + gamma z_t, z = standardised log dollar volume
(larger leg, relative to its trailing 60-session median, causal). gamma > 0 would say heavy volume moves the centre for good, i.e. the
Engelberg-Gao-Jagannathan mechanism written into the model: on such a day the filtered centre moves toward the price, the deviation the
rule sees shrinks, and it declines to trade of its own accord. `CovPathMCMC`, sampled in (log h, log V, w, gamma).
EXACTNESS. The path's precision stays tridiagonal with a day-specific q, so the O(T) integral is unchanged. `_forward_v` equals a dense
multivariate-normal log-likelihood AND the exact filtered centre to 1e-8 with a different q every day, and reduces exactly to
`_forward` when q is constant (tests/test_online.py, both pass). Same for `_forward_vv` with both variances day-specific.
A. IDENTIFIABILITY (stage 14, T = 504, 6 paths per cell). gamma is recovered with NO false positives (at gamma = 0 the posterior
   excludes zero 0% of the time at every drift level, median -0.05 to +0.06) but only once the centre genuinely moves:
   drift sqrt(q0)/s = 0.05: gamma = 1 recovered as 0.16, excludes zero 0% -- NOT identifiable
   drift 0.15: gamma 1 -> 0.89, gamma 2 -> 1.94, excludes zero 100%
   drift 0.40: gamma 1 -> 0.86, gamma 2 -> 1.99, excludes zero 100%
   Side effect, and the October problem again: with a drifting centre the half-life and s inflate badly (truth 20 and 1.0 read as
   64-121 and 1.8-2.4 at drift 0.15, and 125-241 and 2.5-4.0 at drift 0.40). Adding gamma does not fix the slow-reversion/drifting-centre
   confusion; it adds a third way to explain the same variance. Filtered-centre RMSE improves only when drift AND gamma are both large
   (drift 0.40: 0.88 vs 1.66 at gamma 1, 1.10 vs 4.36 at gamma 2); at gamma = 0 or moderate drift it is slightly worse.
   REAL DATA SIT IN THE UNIDENTIFIABLE REGIME: implied daily drift sqrt(q)/s is 0.046 (median) for CRSP same-industry stock pairs,
   0.061 for the wide 300-pair screen, 0.064 country ETF pairs, 0.100 multi-asset ETF pairs; only 11-19% of pair-periods exceed 0.15.
B. POOLING (stage 15). gamma is a market property, not a pair's, and the likelihood separates, so the pooled profile over 6,000
   pair-periods (3M observations), each pair's (h, s, q0) held at its gamma = 0 posterior median (a CONSERVATIVE choice), gives
   gamma = +1.50, 99% of pairs positive, log-LR over gamma = 0 of 274,832. This is how the filter's information is recovered:
   pooled across pairs, not inside one window.
C. THE CONTROL, AND IT MATTERS (stage 16). Volume is correlated with volatility, and the stage-15 model lets only the PERMANENT
   variance respond to z, so ordinary volatility clustering has nowhere to go but gamma. Adding a transitory loading
   log v_t = log v0 + delta z_t and profiling jointly (1,200 pair-periods, 12x12 grid):
     joint maximum gamma = +0.4, delta = +0.6;  gamma at delta = 0 was +1.4;  delta at gamma = 0 is +0.6
     log-LR joint over gamma-only 20,414;  log-LR joint over delta-only (gamma = 0) 981
   So TWO THIRDS of the stage-15 gamma was volatility clustering misattributed to the permanent channel. What survives: volume raises
   BOTH variances, the permanent one by x1.49 / x2.23 / x3.32 at a 1 / 2 / 3-sd volume day, and that permanent-specific loading is
   real (log-LR 981 over gamma = 0). But delta > gamma, so the permanent SHARE actually FALLS slightly on high-volume days
   (0.037 -> 0.025 at z = 2). Volume marks "more variance of both kinds", not "more permanent repricing" in proportional terms.
READING. The trade-level result (high volume -> worse trades, -9.5 bp against +27.7 bp) is therefore explained by RISK rather than by
permanence: a trade entered on a volume spike faces x2.2 the permanent drift and x3.3 the transitory variance in absolute terms, for the
same fixed band. The implied fix is risk scaling rather than a permanence veto -- consistent with the much stronger volatility-regime
feature (20d/252d vol > 1.4: -192.8 bp) and with causal volatility targeting lifting the stock book 0.20 -> 0.53 (2026-11-08 precision).

## 2026-11-08 — RESULT: THE PROPOSAL'S OWN POLICY SET ON STOCK PAIRS (`scripts/18`, `19`), development 2003-2012 only
Hjalmar corrected a drift on my part: earlier runs had slid into z-score rules, rolling-mean centres and band widening, none of
which are in the proposal. These two stages run the proposal (ProjectProposal_DataDriven.pdf S3) UNCHANGED -- joint (kappa, s, mu)
posterior under its own priors, Bertram's m*(theta, c), entry at |S - mu_hat| >= m*, exits FROZEN at entry (opposite boundary,
4 s0 stop, 20-session cap), next-session fills, fixed round-trip cost scenarios -- with the only change being the asset: S&P 500
same-industry stock pairs (the class the posterior screen picked) instead of crack spreads. 1,500 pair-periods, refit every 5
sessions on the trailing 252. GridOU.draws added: joint (kappa, s, mu) draws from the proposal's posterior, exact up to its grid.
H2, INDEPENDENT POLICIES (net P&L per pair-period, log-spread units per unit gross notional):
  cost bp             0       5      10      20      40   break-even
  z = 2          0.0009  0.0005 -0.0000 -0.0010 -0.0028    10 bp
  MLE plug-in    0.0037  0.0027  0.0000 -0.0032 -0.0088    10 bp
  posterior plug 0.0054  0.0034  0.0021 -0.0009 -0.0067    17 bp
  filter .90/.25 0.0001  0.0016 (t 2.06) 0.0014 -0.0001 -0.0002   19 bp
  filter .95/.25 0.0002  0.0016 (t 2.21) 0.0011 +0.0003 -0.0001   35 bp
  * Bertram beats z = 2 by about 5x at 5 bp -- the replication's value proposition holds on this asset.
  * The POSTERIOR plug-in beats the MLE plug-in at every cost and lifts break-even 10 -> 17 bp: propagating posterior uncertainty
    into the threshold is worth something. This is the clearest positive result for the Bayesian layer in the whole project.
  * The gate doubles break-even again (35 bp) and is the only policy still positive at 20 bp -- but see H3.
H3, THE MATCHED REPLAY (section 5), 5 bp, accept-or-skip on the baseline's OWN 9,307 trades -- AND IT FAILS:
  cell       accepted  accepted bp  baseline bp  count-matched  p_count  depth-matched  p_depth
  0.80/0.25       536         2.22         7.87           7.62     0.64           5.66     0.59
  0.90/0.25       383        -9.21         7.87           7.42     0.83           5.91     0.80
  0.95/0.25       280        -8.10         7.87           7.48     0.78           6.12     0.74
  0.90/0.50      1276         1.08         7.87           7.79     0.78           6.66     0.72
  Random count-matched subsets of the baseline beat the gate's picks 59-83% of the time, and depth-matched subsets 59-80%.
  THE GATE DOES NOT SELECT BETTER TRADES. Its advantage as an independent policy comes from differences in timing and position
  occupancy created by abstention -- exactly the selection effect the proposal's section 5 was written to detect, now detected.
Diagnostic: Bertram's band at these costs is ~0.20-0.34 s, and the median entry sits at 3.3x the band (29.5% within 2x). So the
rule trades often on a narrow band, which is Bertram's correct prescription at low cost, not a degeneracy.
READING for the paper: on an asset where the method works, the Bayesian contribution is in the THRESHOLD (posterior plug-in beats
MLE plug-in, break-even 17 vs 10 bp), not in the GATE (fails the matched replay). That is a direct, controlled answer to H2 and H3,
and it is consistent with the October crack-spread finding that the gate trades less and earns less -- but now with the control.

## 2026-11-26 — RESULT: the frozen posterior + Bertram engine on every futures calendar spread and butterfly (`experiments/futures_spreads/`), DEVELOPMENT <= 2017 ONLY
**Pre-registration.** `experiments/futures_spreads/PREREG.md`, written before any universe P&L was seen. It records one dated deviation: the permutation null is a bridge, so it was replaced by resampling with replacement, and both nulls are reported. Full write-up: `OVERNIGHT_2026-11-26.md`. 2018+ was never loaded.

**Results**
- **HE[V][Z0] (yesterday's hog result) was partly stale December prices.** Gated on volume, it makes about $250 a year per lot. The feed's open interest is unusable for this check: it reports 0 while contracts trade 1,000+ a day.
- **420 combos in 35 markets.** Butterflies earn and calendar spreads about 0, which matches 2026-10-25.
- **Livestock butterflies (21), one lot each:**
  - $11.2k / $12.0k a year, daily Sharpe 1.70 / 1.30 (2000-10 / 2011-17), every year positive;
  - survives a one-session delay, a volume >= 100 gate, every vote / cap / prior setting, and up to 4-6x the cost.
- **Nulls.**
  - Against the random-walk null, every variant passes every book test (25 reps).
  - Against the bridge null, the prior variants' universe-wide profit is NOT significant (a: 1.30 vs 1.53). Livestock butterflies beat it in all variants: 2.31 / 1.84 / 1.78 vs 1.22 / 0.40 / 0.45.
- **The HW10-style seasonal z = 2 benchmark loses** on the same universe (-0.96 / -1.35).

**Proposed validation (not run, Hjalmar's call).** 21 livestock butterflies, variant (a), frozen code, entries 2018-20, CUT 2020-12-31. Success = mean net per trade > 0 with t >= 2 AND dollar Sharpe >= 0.5.

## 2026-11-26 (midday) — MCMC in the engine, look-ahead audit, the proposal's benchmarks (`experiments/futures_spreads/`), DEV <= 2017
**MCMC.** `mcmc.py` adds the submitted proposal's posterior (priors on log h, log s, mu; graded `log_post`), sampled by 500 persistent Metropolis-Hastings chains, as variants (am) and (a0m).
- Validated against `JointMH` (4 x 20,000) on the identical target, 144 days: 0 decisions differ, median quantile gap at the Monte Carlo floor.
- Livestock butterflies with (am): $7.5k / $6.5k a year, daily Sharpe 1.47 / 0.91. Exact draws (a): 1.76 / 1.36.
- MCMC trades about half as often because the log-uniform half-life prior puts about 30% of its mass on half-lives of 200-2,000 sessions (density proportional to 1/(phi |log phi|)).

**Audit.** `audit_lookahead.py` corrupts all prices and volumes after a cutoff, rebuilds everything, and requires every decision before it to be identical: 600 / 600 pass.
- Positive control: a planted one-day leak is caught in 13% of checks, so a systematic leak would fail about 18 of 138.
- Fixed: one shared random stream across overlapping contract years coupled votes across the cutoff. There is now one stream per contract year, and all real data was rerun.
- Universe check: hogs with May included gives the same result.

**Benchmarks.**
- MLE plug-in: -0.13 / -0.25 overall, 1.12 / 1.24 on livestock.
- Gatev rolling z = 2: -1.80 / -4.66 overall, 0.70 / 1.64 on livestock.
- Against the posterior: 0.68 / 1.27 exact, 0.69 / 1.02 MCMC.
- Reading: the posterior beats the plug-in by abstaining when uncertain; on livestock flies every rule earns.

**Validation proposal.** Primary rule changed to (am), MCMC, with (a) reported alongside. Still not run; Hjalmar's call.

## 2026-12-15 — POST-HOC: annual walk-forward fly re-selection (written before any code)
**Status: post-hoc.** Added after seeing the 2018-25 frozen result: with the fly list never updated, the edge decays after
2020 (2018-25 MCMC at 40x: Sharpe 0.64, 2021-24 near 0 bp per trade). Hypothesis: the list goes stale. The registered
2018-20 test and its pass are unaffected; whatever this shows is reported as post-hoc.

**The rule (one rule; no other frequency, threshold or window is tried).** Each January 1 of year Y, rerun the rule-B
selection test unchanged: pooled within-year Dickey-Fuller t, p from 200 random-walk paths per fly, select at p < 0.001.
Every input is cut at Dec 31 of Y-1:
- scored contract years: front leg expiring <= Y-1;
- candidates: flies with >= 3 such contract years. (Rule B fixed the candidates at "3 contract years by 2010"; that would
  look ahead for Y <= 2010 and lock out every fly that appears later.)
- liquid delivery months (which flies exist): the same rule (median peak open interest >= 5% of the busiest month) on
  contract years expiring <= Y-1, using every contract year in the data. The 2005 floor is dropped in this mode: it would
  leave one contract year in 2006.
- Not cut: first-notice / last-trade dates. They are exchange calendar dates, published when a contract is listed.

**Trading.** Year Y's list gates new entries whose signal day is in Y. Open trades in flies that drop out run to their
normal exit; there are no new entries in them. A newly added fly's fly-years get the same prior (earlier contract years
as 250 sessions) and warm-up as any fly-year. Vote, keep, exits, costs, sizing and margin are unchanged.
Config: `flies.select.mode = fixed | annual` (default fixed, so every existing result reproduces). Each year's list:
`results/extension/tables/E_selection_by_year.csv`.

**Tests before any run.** (1) Altering any price or volume after Dec 31 of Y-1 leaves year Y's list unchanged. (2) mode
fixed reproduces the frozen 2018-25 run exactly (same trades, same Sharpe).

**Step 3, validation on 2000-17 only.** Trade 2006-17 (the first list has >= 5 years of history), fixed vs annual, MCMC
and MLE, lev 10, base cost and +1 tick. Reported: Sharpe, HAC t, return / yr, max DD, trades / yr, average list size,
turnover per year. Caveat: the fixed arm's list was chosen on 2000-10, so 2006-10 is in sample for it (this favours fixed).
The result is written here before step 4, whatever it shows.

**Step 4, 2018-25, run once.** Annual mode, MCMC and MLE, lev 10 (primary) and lev 40 with the settings that reproduce
the frozen 40x run (431 trades, $1,544,159). Compared with fixed on 2018-20, 2021-25 and 2018-25 separately. No reruns
with changes after seeing step 4; a bug stops the work, is documented here, and goes to Hjalmar.


## 2026-12-15 (later) — RESULT, step 3 of the annual re-selection: validation on 2006-17 (written before step 4)
**Before any result: one bug, fixed.** The first step-3 attempt stopped with `KeyError: 'ES'` before producing any
number: annual lists can select markets that no fixed list ever held, and 14 universe markets (6E, 6J, 6S, ES, NQ, PL,
PA, ZR, ZT, ZF, ZN, ZB, UB, LBS) had no tick size in `cost.tick`. Added each one's current exchange minimum tick, and a
test that every universe market has one. No fixed-mode result changes (no fixed list holds these markets).

**Tests (all pass before the runs).** (1) Altering prices, volume and open interest after Dec 31 of Y-1 leaves the 2008
and 2019 lists unchanged; altering them before the cut changes the list (positive control). (2) Fixed mode with the
new code reproduces the frozen 2018-25 run at 40x with stop 2: 431 trades, every daily row identical, Sharpe 0.64,
$1,544,159. Check of the strict rule: for every fly scored in both, the annual 2011 and 2018 lists give the same t and
p (within 5e-7) and the same in/out decision as the frozen lists (180 and 185 flies). They differ only in which flies
exist under the strict universe: 2011 drops HE[J][M0][N0], HG[K][N0][U0], ZC[N][U0][Z0] and adds HG[K][M0][N0],
HG[V][X0][Z0]; 2018 drops ZC[N][U0][Z0] and adds 6C[U][Z0][H0], ES[M][U0][Z0].

**Result, trading 2006-17, lev 10** (`results/extension/tables/E_validation_2006-17.csv`, `E_lists_2006-17.csv`):

| list | tick | book | trades / yr | Sharpe | HAC t | return / yr | max DD |
|---|---|---|---|---|---|---|---|
| fixed | +0 | MCMC | 66.6 | 2.20 | 9.07 | 5.3% | 2.1% |
| fixed | +0 | MLE | 79.1 | 1.98 | 8.37 | 5.0% | 2.3% |
| annual | +0 | MCMC | 59.1 | 1.62 | 5.96 | 4.2% | 6.4% |
| annual | +0 | MLE | 75.3 | 1.51 | 5.65 | 4.0% | 6.4% |
| fixed | +1 | MCMC | 66.6 | 1.45 | 6.05 | 3.6% | 2.7% |
| fixed | +1 | MLE | 78.3 | 1.15 | 5.08 | 2.9% | 2.9% |
| annual | +1 | MCMC | 58.9 | 1.01 | 3.85 | 2.7% | 7.0% |
| annual | +1 | MLE | 75.2 | 0.79 | 3.06 | 2.2% | 7.0% |

Lists: fixed 100 flies throughout. Annual: 69 flies in 2006 growing to 104 in 2017, average 93.8; turnover
(added + dropped) / 2 / size averages 7.4% a year (15.6% in 2008, 1.4% in 2017).

**Split by sub-period** (means of the calendar-year values in each run's per-year table; the step-3 script kept
summaries only, so these are not Sharpes on the pooled daily returns):

| book, tick | list | 2006-10 return | 2006-10 Sharpe | 2011-17 return | 2011-17 Sharpe |
|---|---|---|---|---|---|
| MCMC +0 | fixed | 7.4% | 2.89 | 4.0% | 1.85 |
| MCMC +0 | annual | 5.2% | 1.94 | 3.6% | 1.72 |
| MLE +0 | fixed | 6.3% | 2.35 | 4.2% | 1.81 |
| MLE +0 | annual | 4.7% | 1.59 | 3.6% | 1.68 |
| MCMC +1 | fixed | 5.0% | 1.97 | 2.7% | 1.18 |
| MCMC +1 | annual | 3.2% | 1.21 | 2.3% | 1.09 |
| MLE +1 | fixed | 3.5% | 1.27 | 2.6% | 1.09 |
| MLE +1 | annual | 2.4% | 0.84 | 2.0% | 0.87 |

**Reading.** Annual re-selection did worse than the fixed list in the validation sample, at both costs and for both
books. Most of the gap is 2006-10, where the fixed list is in sample (it was chosen on 2000-10). But annual is also
behind in 2011-17, where neither list has seen the data: MCMC trails in 5 of 7 years (by 0.4 points of return a year
on average), MLE in 4 of 7. So the validation sample gives no support to "the list goes stale": a list chosen once on
2000-10 traded 2011-17 at least as well as a list refreshed every January. Step 4 runs once as registered.

## 2026-12-15 — FIX: `--lev` trade table in the scaled book's own dollars (no 10x number changes)
`--lev L` runs the 10x book and multiplies every daily return by L/10 (Sharpe unchanged). The equity, drawdown,
leverage and margin of the scaled book were right, but its trade table multiplied each trade's dollars by the flat L/10,
while the scaled book's positions are the 10x book's times k_t = (L/10) x (scaled equity / 10x equity), which grows as
the scaled book compounds faster. In the 2018-25 MCMC run at 40x with stop 2 the trades summed to $486k against an
equity change of $544k. Now (`engine.scaled`, using the engine's position log): each position's daily P&L is x k_t, a
trade's P&L is the sum of its days, and the trades add up to the equity change exactly (`tests/test_scale.py`). Lots
and notional are x k on the entry day, bp / trade follows, and the deepest open loss (a share of equity) is x L/10.
Nothing at 10x changes; at other leverage only the trade table (bp / trade, win rate, worst trade) changes.
