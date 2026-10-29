# Error analysis: what drives the error, and what to work on

16 October 2026. Branch `build-proposal` (uncommitted). Development data only (2010–2017); validation and test untouched.
Every number below comes from a script and a results directory listed at the end.

## Read this first

1. **One number drives almost all estimation error: κT, the number of reversion times in the window.** The daily volatility σ
   is pinned down by any window (±5%); the reversion speed κ is not. The stationary scale is s = σ/√(1−e^{−2κ}) ≈ σ/√(2κ),
   so a 10% error in κ becomes a 5% error in s, and therefore in the threshold m*. The measured slope is −0.49.
2. **The proposal's joint posterior overshoots toward "no reversion".** Conditioning on the first observation and putting a
   wide prior on μ (5 s_dev) gives slow-reversion draws a lot of weight. At realistic designs (κT ≈ 3–9) the median half-life
   is 3–5× too long, s and m* are 46–70% too large, and the centre's uncertainty is about 3 stationary sds. **This is why the
   filter almost never fires**: p ≈ 0.5 and U ≈ 0.4–0.5 at every entry, whatever the market does.
3. **Two small changes fix most of it in simulation**, and both keep the honest boundary coverage that is the joint model's
   point: the exact likelihood (add the first observation's stationary density), or a narrower prior on μ (2 s_dev instead
   of 5). At half-life 20 and a 252-day window: m* error 0.46 → 0.20 (exact) or 0.26 (2 s_dev), sampler convergence 88% → 98%.
   On the real entries the fixes make the gate fire 4–6× more often (37–45 of 211, against 8), but the trades it accepts did
   worse than those it rejects (−$0.53 against −$0.04 per trade; about 1 standard error, so no support for H2).
4. **On the real 2010–2017 trades, nothing the model computes predicts P&L.** Predicted gain against realised has correlation
   −0.07. The one variable that does matter is a volatility mismatch: a contract is held in its volatile front months but
   fitted mostly on its quiet deferred months. Volatility during trades is 1.27× the window's, and stops fire 25% of the time
   when the mismatch is high, against 6% when it is low.
5. **Decisions for the group before validation:** (a) the likelihood or μ prior, (b) the plug-in benchmark's exits (48% of
   its entries start past the profit target), (c) a volatility-aware scale for exits and stops, (d) the 20-session cap.

---

## 1. The error chain

Each estimated quantity feeds the next, so trace the error from the data to the trade:

| step | quantity | how well a window knows it | why |
|---|---|---|---|
| 1 | daily volatility σ | ±5% (sd of log error 0.050), any design | every day is an observation of it |
| 2 | reversion speed κ | ±67–82% (sd of log error), biased | only κT independent "reversions" in the window |
| 3 | stationary scale s = σ/√(1−e^{−2κ}) | inherits half of κ's error, with opposite sign | the formula: slope of log s error on log κ error = −0.49 |
| 4 | threshold m* | at your cost (ĉ = c/(√2 s) ≈ 0.01), m* moves almost one-for-one with s | Bertram's fixed point with tiny cost |
| 5 | centre μ | sd ≈ s·√(2/κT): 0.48 s at κT 8.7 | the mean of κT independent pieces |
| 6 | boundaries μ ± m* | both errors add; at κT ≈ 9 the centre's (0.5 s) is about 2× m* itself | m* ≈ 0.25–0.3 s at your costs |

The textbook version of steps 1–3: drift parameters are far harder to estimate than the diffusion parameter (Tang & Chen 2009),
and κ's maximum-likelihood bias grows like 1/T (Yu 2012). The MLE's κ bias tracks κT closely:

| half-life (sessions) | window | κT | MLE κ bias (log) | fixed-centre posterior | joint (proposal) | exact likelihood |
|---|---|---|---|---|---|---|
| 5 | 252 | 34.9 | +0.08 | +0.03 | −0.07 | −0.06 |
| 20 | 504 | 17.5 | +0.18 | +0.03 | −0.24 | −0.14 |
| 20 | 252 | 8.7 | +0.28 | −0.02 | **−1.16** | −0.51 |
| 20 | 126 | 4.4 | +0.54 | +0.03 | **−1.59** | −0.62 |
| 60 | 252 | 2.9 | +0.77 | +0.20 | **−1.38** | −0.52 |
| 60 | 126 | 1.5 | +1.33 | +0.56 | −1.37 | −0.44 |

Read +0.28 as "κ overstated by e^0.28 ≈ 1.3×, so reversion looks faster than it is". Read −1.16 as "κ understated 3.2×, so
the half-life looks 3.2× too long". The MLE errs toward fast reversion (the classic Kendall/Marriott–Pope bias). The
proposal's joint posterior errs much further toward slow reversion. Your real windows have fitted half-lives of 35–40
sessions on 252 days, so κT ≈ 4–5: exactly where both errors are large.

**What it costs in the threshold** (median |m* error| as a share of the true m*; signed error in brackets):

| half-life / window | κT | MLE | fixed centre | joint (proposal) | exact likelihood |
|---|---|---|---|---|---|
| 5 / 252 | 34.9 | 0.06 (−0.03) | 0.06 (−0.01) | 0.07 (+0.02) | 0.07 (+0.02) |
| 20 / 504 | 17.5 | 0.08 (−0.05) | 0.07 (−0.01) | 0.15 (+0.09) | 0.10 (+0.05) |
| 20 / 252 | 8.7 | 0.11 (−0.09) | 0.13 (0.00) | **0.46 (+0.46)** | 0.20 (+0.17) |
| 20 / 126 | 4.4 | 0.19 (−0.17) | 0.19 (0.00) | **0.70 (+0.70)** | 0.28 (+0.24) |
| 60 / 252 | 2.9 | 0.26 (−0.23) | 0.21 (−0.06) | **0.57 (+0.57)** | 0.25 (+0.20) |

The MLE's bands come out too narrow; the joint posterior's come out far too wide.

## 2. Why the joint posterior overshoots, and how to fix it

**Mechanism.** The likelihood conditions on the first observation, so the centre μ enters only through the intercept (1 − e^{−κ})μ.
As κ → 0 the intercept vanishes and the data stop saying anything about μ. In that corner the posterior is weighted by how much
room the μ prior allows, and N(μ_dev, (5 s_dev)²) allows a lot. So slow-reversion draws gain weight, each with a large s and an
unpinned μ.
- **Tail mass:** at half-life 20, a 252-day window has a median posterior probability of 45% that the half-life is more than 4×
  the truth.
- **What follows:** s and m* are overstated, sd(μ) is inflated, and the banana-shaped posterior is harder to sample.
- **Literature:** near-unit-root posteriors are known to depend on the prior for the process mean, and improper or flat
  treatments are unsuitable (Schotman & van Dijk 1991; Sims & Uhlig 1991 on flat-prior AR(1) inference).

**It is not a sampler bug.** The sampler matches an independent 3-D quadrature (`tests/test_mcmc.py`). It is the posterior your
specification defines.

**Within a design, the error tracks how much the window wandered, not where it started.** Rank correlations with the joint m*
error, by design (median across designs):

| window feature | correlation |
|---|---|
| sample sd / true s | +0.89 |
| MLE κ error | −0.96 |
| net drift over the window | +0.17 |
| distance of the window mean from μ | −0.01 |
| distance of the start from μ | −0.04 |

A window that happens to look like a random walk pushes the posterior into the slow corner.

**Fixes, half-life 20 and 60 on 252-day windows** (each holds everything else as in the proposal):

| specification | \|m* error\| hl 20 / 60 | P(half-life > 4× truth) | converged | 90% coverage of m* | coverage of upper boundary |
|---|---|---|---|---|---|
| μ prior 2 s_dev | 0.26 / 0.34 | 0.31 / 0.36 | 98% / 98% | 0.92 / 0.96 | 0.98 / 0.99 |
| **μ prior 5 s_dev (proposal)** | **0.46 / 0.57** | **0.45 / 0.50** | **88% / 88%** | **0.86 / 0.92** | **0.98 / 1.00** |
| μ prior 10 s_dev | 0.71 / 0.80 | 0.54 / 0.60 | 66% / 79% | 0.81 / 0.87 | 0.98 / 1.00 |
| exact likelihood, 5 s_dev | 0.20 / 0.25 | 0.26 / 0.29 | 98% / 98% | 0.90 / 0.95 | 0.97 / 0.97 |
| fixed centre (old proposal) | 0.13 / 0.21 | — | — | 0.91 / 0.94 | **0.26 / 0.12** |

- **The exact likelihood** adds log N(y₀; μ, s²) for the first observation, which treats the window as a stationary OU from its
  start. It gives the best threshold accuracy, convergence and calibration. Its assumption is that the window started in the
  stationary distribution. A smaller prior width is the cheaper alternative, but the result then depends on a prior constant.
- **Keep the free centre either way.** It is the only specification whose boundaries μ ± m* are calibrated (0.97–0.98, against
  0.12–0.26 with the centre fixed). That is the proposal's main H1 claim, and it survives both fixes.
- **Coverage across all designs** (`sim_report.txt` §5): joint κ/s/m* 0.84–0.98 and μ/boundaries 0.89–1.00; exact likelihood
  0.86–1.00 and 0.90–0.99.

## 3. Why the filter almost never fires

The gate needs U ≤ u₀ and p ≥ p₀. Both are set by the posterior's width, not by the market.
- **U is about 0.7 × ½ sd(log κ)** (correlation 0.87 in simulation; on real data U ≈ 0.67 sd(log s) and sd(log s) ≈ 0.50
  sd(log κ)). So U measures the κ uncertainty, through the coupling in section 1.
- **U ≤ 0.25 needs κT ≳ 35**: a half-life of 5 sessions or less on a 252-day window. At κT ≤ 17.5 it essentially never holds.
- **U ≤ 0.5 does not separate good windows from bad.** It passes 84–85% of half-life-60 windows (κT 1.5–6) but only 39–70% of
  half-life-20 windows, because when the data say little the posterior of s is held in by its prior.
- **p ≈ 0.5 because the centre is unknown.** On the real development entries the posterior sd of μ is 3.3 stationary sds. The
  median entry is 2.6 m⁰ from the MLE centre, yet only half the posterior boundaries agree it is past them (median p 0.52). In
  simulation at κT 8.7 the posterior sd(μ) is 2.7 s, against an actual centre error of 0.5 s. The posterior is 5–6× more unsure
  of the centre than it needs to be, and that is the tail of section 2 again.

**On the real development entries** (211 MLE-baseline signals, the posterior re-run under each specification;
`real_variants_report.txt`):

| specification | median posterior half-life | sd(μ) / s₀ | median p | converged | pass (p 0.8, U 1.0) | pass (0.9, 0.5) | pass (0.8, 0.5) | mean gross at p ≥ 0.8: accepted vs rejected |
|---|---|---|---|---|---|---|---|---|
| joint (proposal) | 200 sessions | 3.38 | 0.52 | 87% | 8 | 1 | 6 | +0.11 (8 trades) vs −0.14 |
| exact likelihood | 111 | 1.71 | 0.67 | 96% | 37 | 6 | 31 | −0.53 (37) vs −0.04 |
| μ prior 2 s_dev | 178 | 1.66 | 0.42 | 93% | 45 | 24 | 38 | −0.65 (45) vs +0.01 |

- **The fixes make the gate fire 4–6× more often**, because they halve the centre's uncertainty.
- **Still probably short of 30 validation trades.** Scaled from 8 development years to 3 validation years, the best cells give
  roughly 12–17 trades across both spreads. The proposal's fallback, "insufficient validation evidence", stays likely unless the
  grid changes, and that would be a further deviation.
- **The trades the gate accepts did worse, not better.** Accepted −$0.53 and −$0.65 per trade against −$0.04 and +$0.01 for
  rejected. With about 40 accepted trades this is roughly 1 standard error, so read it as "no support" rather than "harmful".
  The sign makes sense, though: the gate picks the most stretched entries, and on these spreads stretched deviations tended to
  continue (DECISIONS 2026-10-12).
- **On real data the slow-reversion posterior may simply be right.** Real windows give posterior median half-lives of 111–200
  sessions against the MLE's ~35, which fits the finding that these spreads are close to random walks. In simulation, where the
  truth is OU, the same tendency is an overshoot.

## 4. What explains the real trading P&L (2010–2017, 211 baseline trades, $0.05/bbl)

**The model's own forecast carries no information.** The OU model predicted an average gain of +$0.65/bbl per trade over the
actual holding period; the realised average is −$0.13 (slope of realised on predicted −0.44, correlation −0.07). This matches
the earlier finding (DECISIONS 2026-10-12) that fixed-contract crack spreads are close to martingales. Entry depth predicts the
*model's* gain (ρ +0.46) but not the realised one (ρ −0.11).

**Where the money goes:**

| exit | trades | mean gross $/bbl | total $/bbl | vol during trade / window |
|---|---|---|---|---|
| profit | 65 | +2.61 | +169.5 | 1.17 |
| stop | 29 | −3.48 | −100.8 | 1.85 |
| timeout | 117 | −0.82 | −95.5 | 1.28 |

**The only variable that explains realised P&L is the volatility mismatch.** Rank correlation with realised gross: daily
volatility during the trade ÷ the window's, ρ = −0.21 (p < 0.01); the window's volatility level, +0.15 (p = 0.03). None of the
posterior quantities show anything: p, U, sd(log κ), sd(μ), the tail mass, the half-life (all |ρ| ≤ 0.11, p ≥ 0.11).

- **Size:** volatility during trades is 1.27× the window's (IQR 1.05–1.63).
- **Stops:** the stop rate is 6% / 6% / 25% across the terciles of the ratio.
- **Distance to expiry:** entries 25–40 sessions from the deadline (158 trades) run at 1.35× the window's volatility and lose
  $0.32 per trade. Entries 40–60 sessions out (53 trades) run at 1.16× and gain $0.45.

This is the futures maturity effect, the Samuelson hypothesis: volatility rises as delivery approaches, and in commodities it is
tied to mean reversion in the spot price (Bessembinder et al. 1996). A 252-day window is mostly the contract's quiet deferred
life, while the trade happens in its loud front life. So s₀ from the window understates the risk exactly when the stop is
measured in s₀.

## 5. The plug-in benchmark is half one-day trades

The plug-in enters on the posterior-median centre, but the common exits use the MLE centre. **48% of its entries are already
past the MLE profit target when signalled.** They exit the next session (median holding 1) with a mean gross of +$0.08; the
rest hold 20 sessions with a mean gross of −$0.20. As specified it is not a meaningful benchmark. Fix it the way the proposal
already handles the stop: exclude entries that are already past their exit, or give the plug-in its own frozen centre and
target.

## 6. What to work on (ranked)

1. **Decide the μ specification:** exact likelihood (my recommendation, the best on every simulation row) or a 2 s_dev prior.
   It makes the estimates and the H1 study honest. On the real entries it does not make the gate profitable (section 3), so do
   not adopt it expecting H2 to turn positive. Either is a documented deviation from the submitted text, which the template
   allows. Then rerun:
   `python -m ouspread calibrate --paths 500` (about 35 min) and `python -m ouspread proposal --period dev`.
2. **Fix the plug-in's exits** (section 5).
3. **Make the scale volatility-aware for exits and stops:**
   - estimate the daily volatility from the most recent month of the held contract, or scale s₀ by the maturity effect;
   - or restrict entries to 40+ sessions before the deadline;
   - test on development data only, and log each specification in DECISIONS.
4. **Revisit the 20-session cap:** 55% of baseline trades end by timeout and only 31% reach the profit target.
5. **Only then** freeze the protocol and run validation (2018–2020) once.

**What none of this changes:** the predictability test (DECISIONS 2026-10-12) found no tradable reversion in these spreads,
and section 4 confirms the model's predicted gains do not show up. These fixes make the estimates honest and the comparison
fair. They do not create an edge. A null H2 with a well-calibrated H1 is still a strong, honest project.

---

### Provenance

| what | script (experiments/hjalmar/) | output (results/) |
|---|---|---|
| simulated per-path errors, 9 designs × 200 paths, 4 estimators + 2 prior widths | `error_sim.py`, `error_sim_report.py` | `20261016_error/error_sim.csv`, `sim_report.txt` |
| real trades enriched with error variables | `error_trades.py` | `20261016_error/trades_enriched.csv`, `trades_report.txt` |
| real entries under the posterior variants | `error_real_variants.py` | `20261016_error/real_variants.csv`, `real_variants_report.txt` |
| development backtest and calibration it starts from | CLI `proposal`, `calibrate` | `20261015_230722_proposal_dev`, `20261015_230850_calibration` |

### References

- Tang, C. Y. & Chen, S. X. (2009). [Parameter estimation and bias correction for diffusion processes](https://ideas.repec.org/a/eee/econom/v149y2009i1p65-81.html). *Journal of Econometrics* 149, 65–81.
- Yu, J. (2012). [Bias in the estimation of the mean reversion parameter in continuous time models](https://ideas.repec.org/a/eee/econom/v169y2012i1p114-122.html). *Journal of Econometrics* 169(1), 114–122.
- Schotman, P. & van Dijk, H. K. (1991). [On Bayesian routes to unit roots](https://personal.eur.nl/hkvandijk/PDF/Schotman_and_Van_Dijk_1991_JoAE_bayes_routes_to_unit_roots.pdf). *Journal of Applied Econometrics* 6(4), 387–401.
- Sims, C. A. & Uhlig, H. (1991). [Understanding unit rooters: a helicopter tour](https://ideas.repec.org/a/ecm/emetrp/v59y1991i6p1591-99.html). *Econometrica* 59(6), 1591–1599.
- Bessembinder, H., Coughenour, J., Seguin, P. & Smoller, M. (1996). Is there a term structure of futures volatilities? Reevaluating the Samuelson hypothesis. *Journal of Derivatives* 4, 45–58 ([summary and follow-up](https://ideas.repec.org/p/uno/wpaper/2004-03.html)).

---

## Addendum, 21 October: can denoising or other indicators find an edge?

A pre-registered screen (DECISIONS 2026-10-21): 6 signals × 2 spreads × 4 horizons, development years only, martingale null,
a |z| ≥ 3.3 bar plus sign consistency across horizons, spreads and halves.

| signal | result | why |
|---|---|---|
| wavelet soft-threshold denoising (causal) | nothing (z −0.6 to +1.7) | **there is no noise to remove**: daily changes have zero lag-1 autocorrelation and the noise-aware posterior sees the same D/s as noise-free simulations (0.06 against 0.63 with 50% noise). The denoised signal is the raw one (correlation 0.991). |
| near carry (front − next month) | distillate z 8.6–13.6, gasoline −1.4 to −2.3 | **one episode**: early 2011 (WTI glut, product cracks trending up). Without 2011 the effect drops by 80%. The sign-flip null removes trends, so a signal aligned with one long trend looks hugely significant. |
| far curve, inventory surprise, volatility regime | nothing | — |
| inventory vs 5-year seasonal norm | z 1.5–2.2 in both spreads, consistent, robust to dropping any year | **failed** its pre-registered confirmation on 2006–2009 (z −0.6 to +0.8). Dropped. |

So, from 2006 to 2017, nothing in prices, the curve or weekly inventories predicts the change a holder of these contracts
earns. The visible reversion is in the spot margin and the stitched chart (DECISIONS 2026-10-12); the futures already price it.
Method lesson for any later claim: report per-year signs and a leave-one-year-out check next to every z.
