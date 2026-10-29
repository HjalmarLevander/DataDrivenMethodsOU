# Framework: Bertram thresholds with an MCMC posterior, on crack-spread futures

State on 25 October 2026. Every number here comes from `report/research_log/DECISIONS.md` (the date in brackets is the entry). This page explains the model, says which parameters the data can pin down and when, and separates what is confirmed from what is still a hypothesis. Development data only: 2010-17, plus 2006-10..2009-12 as pre-sample. Validation (2018-20) and test (2021-25) are untouched.

## 1. The model

**The spread.** For one delivery month held fixed, the spread is X_t = 42 F^RB_t - F^CL_t (gasoline crack) or the same with HO (distillate crack), in $/bbl. We never difference across contracts.

**The trading model** (the proposal) treats X as an Ornstein-Uhlenbeck process around a centre:

    X_t = mu_t + chi_t,   chi_t = phi chi_{t-1} + eta_t,   phi = e^{-kappa},   sd(chi) = s,   daily shock sd sigma_d = s sqrt(1 - phi^2)
    mu_t = mu_{t-1} + w_t,   sd(w) = tau = r s / sqrt(252)

- kappa is the reversion speed; the half-life is ln 2 / kappa sessions.
- s is the stretch's standard deviation.
- mu is the centre.
- r is how far, in units of s, the centre wanders in a year.

The proposal is r = 0: a constant centre, sampled together with (kappa, s) by Metropolis-Hastings. With r > 0, a Kalman filter integrates the moving centre out inside the same sampler (`models/moving_centre.py`; at r = 0 it is the proposal's exact-likelihood posterior with a flat prior on the centre, and it is tested against brute force).

**The decision.** Bertram's band m* maximises expected profit per unit time. It depends only on s and the round-trip cost c, never on kappa [2026-10-06]. The proposal enters at |X - centre| >= m*. The gate requires that the posterior agrees on the side (p >= p0) and that the threshold noise U = sd(m*) / mean(m*) <= u0. Exits are frozen at entry: the far boundary, a stop, or 20 sessions.

**What the futures market adds.** If the spot refining margin S reverts (an OU around mu), a futures contract for delivery T is its expectation, F_t = mu + e^{-kappa (T - t)} (S_t - mu). Its daily change is e^{-kappa (T - t)} sigma dW. The reversion term cancels: **the contract is a martingale**, and it gets louder as delivery nears [2026-10-22]. So any asset has to pass three questions before Bertram can work on it:

1. Does the underlying revert?
2. Does the traded price already forecast that reversion?
3. Are the traded price's own changes predictable?

For the cracks the answers are yes, yes, no.

## 2. What each parameter does, and when the data can identify it

| Quantity | What it controls | Identified when | Evidence |
|---|---|---|---|
| sigma_d (daily volatility) | the scale of everything | always: error ~ 1/sqrt(2T), about 4% at T = 252 | [2026-10-16] |
| kappa (speed) | how fast you get paid; not the band | only if kappa T is large. At T = 252 the posterior half-life is off by a factor ~2.2 (median abs log error 0.8) at a true half-life of 40 | [2026-10-24 sim], [2026-10-16] |
| s (stretch sd) | the band m* | as well as kappa, because s = sigma_d / sqrt(1 - phi^2): the error in log s is half the error in log kappa | [2026-10-16], [2026-10-24 sim] |
| m* | where to enter | inherits s. At the cracks' cost (c / (sqrt2 s) ~ 0.01), m* ~ 0.3 s and the profit surface is flat, so precision does not pay | [2026-10-07], [2026-10-12] |
| mu (constant centre) | which side, and every exit | the sd of a 252-day centre is 0.32 / 0.44 / 0.59 / 0.73 s at half-lives 10 / 20 / 40 / 80 | [2026-10-08] |
| r or tau (centre drift) | whether the centre moves | **not at T = 252**: power 5-21% at any half-life 10-160 and drift 0.25-8, and the posterior of r equals its prior. At T = 1000 only for half-life ~10. A drifting centre shows up as a slower half-life instead (true 40 with r = 2 is reported as 83 at T = 252, 163 at T = 1000) | [2026-10-24 identifiability] |
| U (the gate's threshold noise) | whether the gate opens | U ~ 0.35 sd(log kappa), so U <= 0.4 needs kappa T well above 252/40. In simulation the band gate trades 1-4 times per 1000 sessions on a half-life-40 OU | [2026-10-16], [2026-10-24 sim] |
| futures premium mu_P - mu_Q | the only expected change of a held contract | not identified: posterior sd 7-9 $/bbl from 252 days | [2026-10-24 Schwartz] |

**Why the drift cannot be learned (the first-principles reason).** Daily changes of X have spectrum f(w) = tau^2 + sigma_d^2 |1 - e^{-iw}|^2 / |1 - phi e^{-iw}|^2. The centre adds a flat floor; the stretch adds a hump that vanishes as w -> 0. The two differ only at frequencies below about kappa, that is, on time scales longer than the half-life. A window of T sessions contains only about kappa T / pi such frequencies: about 1.4 for T = 252 and a half-life of 40. And when the centre wanders a lot, the floor swamps the hump, so the stretch becomes the part you cannot see. Detectability therefore rises and then falls with r.

## 3. Confirmed versus hypothesis

**Confirmed** (on development data, or by simulation where the truth is known):

- Futures cracks show no tradable mean reversion inside a contract. Reversion slopes are at the martingale null for every centre tried [2026-10-12]. Fama b ~ 1: the curve is an unbiased forecast of the reverting margin [2026-10-22]. No price-derived or inventory signal predicts the contract's change in 2006-17 [2026-10-21].
- Reversion visible on a front-month chart is mostly roll jumps between contracts, i.e. seasonal pricing [2026-10-12].
- Even a hindsight centre explains about 1% of 20-session moves, which is at or below what a martingale shows once the hindsight centre's look-ahead is accounted for [2026-10-24 hindsight; corrected 2026-10-24 screen].
- A wider screen finds no spread with a meaningful hindsight ceiling: 3-2-1, gasoline minus distillate, calendar spreads M-M1 and M-M6 for CL, RB and HO, and Brent-WTI. The one candidate, gasoline minus distillate (consistent in 2010-17), reversed sign on 2006-09 [2026-10-24 screen].
- Integrating out the centre makes the entry boundaries honest: 90% coverage 0.91-1.00, against 0.12-0.36 with a fixed centre [2026-10-15]. This is the proposal's methodological claim, and it holds.
- A drifting centre is not identifiable from one series at T = 252 [2026-10-24 identifiability].
- How much better estimation could add, in simulation [2026-10-24 sim]:
  - If the centre is constant, knowing the parameters adds about 17% of P&L, and a 1000-session window gets almost all of it.
  - If the centre drifts, knowing the parameters adds nothing; knowing the exact centre adds about 30%, and no feasible method gets near it.
  - The moving-centre posterior on 1000 sessions tracks a centre shift faster than the 252-session window and with less noise, but every moving-centre P&L is within 2 SE of the window posterior's.
  - On a crack-like martingale the ceiling is zero for every method.
- Gating trades fewer, better trades and earns less in total, in every simulated world [2026-10-08], [2026-10-24 sim].
- Equity residuals revert, but by 3-10 bp against about 14 bp of cost [2026-10-22].

**Hypothesis, not confirmed:**

- The distillate band (p0 0.8, U <= 0.4) earned +35.7 $/bbl over 2010-17 (26 trades). It is the best of 42 cells, the reality-check p is 0.19, and two-thirds of the profit is 2011-12 [2026-10-24 prevalidation]. Nothing in the simulation explains why this gate should work on a martingale.
- That reversion slower than about 60 sessions exists in any of the screened spreads: the screen cannot rule it out (low power) [2026-10-24 screen].
- The 2011-12 story (WTI glut, refinery closures) is general knowledge, not checked against data. Cummins & Bucca (2012) was not read in full.

## 4. Validation plan

The frozen spec [2026-10-24 prevalidation]: the band cell on both spreads, all else as the proposal engine, run once on 2018-20. Primary criterion: distillate net > 0 with mean per trade > 0; inconclusive below 6 trades. About 10 trades are expected.

**What the result can tell us** [2026-10-24 validation power]. A strategy with no edge passes this criterion 44% of the time.

| Outcome | Multiplies the odds of a real edge by |
|---|---|
| success | x1.5-1.9 |
| failure | x0.15-0.5 |
| one-sided t > 1.645 | x4-12, but reached only 13-41% of the time even if the edge is real |

So the run is a coarse check, and a failure says more than a success.

**Options for more power** (decisions for Hjalmar and Jay, to be made before 2018-20 is opened):

1. *As frozen* (recommended minimum). Run once and read it with the table above. Report the one-sided t alongside as a secondary statistic. This adds information without changing the primary criterion.
2. *Validation, then test, pooled.* Run 2018-20 once, then 2021-25 once with the identical spec whatever 2018-20 shows, and read the pooled ~26-30 trades: success x1.8-2.0, failure x0.02-0.3. This uses the test period as a second confirmation rather than for selection, which departs from the proposal's split. It has to be decided now, not after seeing 2018-20.
3. *More spreads.* Not available: the screen found none worth adding.
4. *Loosening the gate.* Ruled out: the added trades are zero-mean [2026-10-24 ladder].

## 5. What this means for the project

On fixed-delivery crack futures, the bottleneck is the instrument, not the estimator. The contract's expected change is about zero by construction. The parameters an estimator could refine (kappa, s, m*, the centre and its drift) either do not move P&L at these costs or cannot be identified from 252 sessions. Bertram plus MCMC can only earn where two things hold:

- the traded price itself reverts: a spot-like or arbitrage-bounded spread, or a basis that must converge;
- costs are large relative to volatility, so that a precise threshold matters.

The defensible contribution for the course paper is the estimation-risk story the proposal promised:

- integrating out the centre makes the boundaries honest;
- the posterior cannot tell a drifting centre from slow reversion at the proposal's window, and says so only through its prior;
- the posterior gate is close to shut at realistic kappa T;
- even an oracle for the parameters adds little.

The validation run then tests the one empirical hint, coarsely.

## 6. Asset sweep (25 October)

`report/research_log/SWEEP_2026-10-25.md` asks whether the setup is right but the spread wrong. It tests 59 futures spreads, twin share classes, SPY against its sector basket and peer-stock pairs, and adds a design map of where the setup can earn. Summary: at daily frequency no available spread has tradable reversion. Calendar spreads revert as a group, too slowly to pay their costs. The setup earns only where the traded price reverts with a half-life under ~20 sessions and cost below ~0.3 sqrt2 s.
