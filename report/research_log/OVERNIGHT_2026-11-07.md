# Overnight, 7 November 2026: the moving-centre MCMC, verified, and what matters with real money

Every number here is in `report/research_log/DECISIONS.md` (entries dated 2026-11-07). Code: `src/project/online.py` (estimators), `src/project/simtrade.py` (trading engine), `scripts/09`–`13`; outputs in `results/extension/tables/`. The studies were pre-registered in DECISIONS before they ran. Development data only: the crack panel is cut at 2017-12-31 the moment it is loaded, so validation (2018-20) and test (2021-25) were never read. No WRDS login was triggered.

## Bottom line

- **The moving-centre MCMC is now verified correct.** It matches brute force to 1e-8, matches the exact grid posterior, and passes simulation-based calibration on 500 datasets. Yesterday's convergence failure came from a funnel in the posterior ("it could be a random walk"); sampling the share w of each day's move that is permanent removed it.
- **On the cracks the answer for real money is no.** On 2010-17 data, stretches do not come back (slope +0.00 and +0.14, against -0.29 for a 40-session half-life). The verified posterior puts 40-60% of each day's move into the permanent part, and distillate looks like a random walk. Every policy loses net of $0.05. This confirms October with a different, verified model.
- **When a spread does revert, what matters, in order:**
  - how fast it reverts: Sharpe 2.3 at a 5-session half-life, 0.5 at 80;
  - no 20-session holding cap: at half-life 80 it takes the Sharpe from 0.54 to 0.05;
  - a longer estimation window: 504 days earns 93-99% of the oracle up to half-life 20;
  - execution delay: next-close fills cost up to 20% of the Sharpe at half-life 5.
  The band objective and moving vs frozen exits do not matter.
- **The moving-centre plug-in is the best feasible policy** in every simulated world that reverts. When the centre really moves, everything feasible earns about 50-60% of what knowing the centre would.
- **The posterior gate is insurance, not alpha.** It lowers the Sharpe while reversion is moderate (half-life 20). But when reversion dies it loses essentially nothing, while drawdown, shadow-P&L and posterior-half-life switches take 160-630 days to react.
- **Even a perfect OU is a slow business.** Half-life 20 gives a single spread a Sharpe of about 1.3 with 4.5 trades a year; confirming it live takes about 2.4 years (5 years at half-life 40).

## 1. The MCMC is now correct, and how we know

The model: x_t = mu_t + y_t, where y is an OU (half-life h, stationary sd s) and the centre mu is a random walk with daily variance q. Unknowns: the whole centre path and (h, s, q).

**What was wrong yesterday.** Updating mu one day at a time never converged: q and the path are too tightly coupled, so the chain cannot move both. The collapsed version (path integrated out) converged on easy paths but not on all of them (max R-hat 2.58 in the jump world).

**Why.** The posterior has a sheet where the OU part vanishes: sigma_d -> 0, q -> the total daily variance, and the half-life becomes unidentified. It means "this could just be a random walk", and at a few hundred days the data cannot rule that out. That sheet holds most of the long half-life tail. In the coordinates (log sigma_d, log q) it is an endless funnel, and random-walk steps tuned to the bulk cannot cross it.

**The fix** is a coordinate change, not a cleverer sampler:

- V = sigma_d^2 + q, the total daily shock variance. The data pin it down.
- w = q / V, between 0 and 1: **the share of each day's move that is permanent.** The funnel becomes the bounded strip w ~ 1.
- A box at 5 prior sds. Beyond it the Cholesky loses precision (at q ~ 1e-200 a chain accepted a garbage likelihood).

w is also the number that matters for trading: w near 1 means nothing reverts.

**How we know it is right** (`tests/test_online.py`, `scripts/09_check_sampler.py`):

| Check | Result |
|---|---|
| Likelihood with the path integrated out vs a dense multivariate normal | equal to 1e-8 |
| Today's filtered centre vs the exact Gaussian conditional | equal to 1e-8 |
| Path draws vs the exact conditional mean and variance | within Monte Carlo error |
| Likelihood differences vs the October Kalman code (`ouspread/models/moving_centre.py`) | agree to < 1e-3 |
| MCMC quantiles vs the exact grid posterior, 4 test paths, long runs | every 5-95% quantile of h, s, q within Monte Carlo noise |
| Simulation-based calibration, 500 datasets from the prior | rank histograms uniform: chi-square p = 0.12 (h), 0.996 (s), 0.17 (q), 0.050 (w), 0.32 (today's centre), 0.063 (mid-window centre); tail shares 4.4-6.6% vs 5% |

Two things learned on the way that matter for any future use:

- **ESS, not just R-hat.** Before the fix, equally long runs gave ESS anywhere from 25 to 4500. Now 16 chains x 5000 iterations (about 2 s on 500 days) gives ESS of a few hundred to a few thousand; check ESS >= 400.
- **A grid check must reach far into the random-walk sheet.** Cutting sigma_d at e^-2 understated the half-life's 90% point by a quarter.

**Stage 8 rerun** (yesterday's centre-path coverage study, which had not converged): max R-hat is now 1.004-1.016 in five of six cells (yesterday up to 2.58). One jump-world path is still at 1.145 (ESS 132); jumps are not what the model assumes. The numbers barely moved: the 90% band for the centre path covers 0.90-0.995 of the true path, with width 1.1-1.4 s when the centre is fixed and 2.6-3.7 s when it moves.

**What w looks like** (posterior median on 500-day windows, 8 simulated paths each, half-life 20 where it reverts):

| World | w: median (range over paths) | half-life, median | P(half-life < 20) |
|---|---|---|---|
| OU, fixed centre | 0.03 (0.01-0.27) | 23 | 0.40 |
| OU, centre drifting 0.1 s a day | 0.15 (0.05-0.25) | 46 | 0.17 |
| random walk | 0.64 (0.15-0.87) | 272 | 0.06 |
| gasoline crack, 2010-17 (section 6) | 0.38 | 81 | 0.20 |
| distillate crack, 2010-17 | 0.57 | 216 | 0.11 |

## 2. Execution choices on a true OU (E1)

Constant OU, 100 paths of 8 trading years each, cost 0.1 s per round trip. Sharpe of daily P&L (flat days included), median over paths. The base rule: max-Sharpe band, fill at the **next** close, exit at the opposite band frozen at entry, stop 3 s beyond the band, no time cap. Each other column changes one thing.

| Half-life | base, 504-day window | same-close fill | 20-session cap | exit at the centre | exits move with the estimates | max-return band | base, 252-day window | oracle |
|---|---|---|---|---|---|---|---|---|
| 5 | 2.29 | 2.75 | 2.26 | 2.60 | 2.32 | 2.26 | 2.24 | 2.33 |
| 10 | 1.81 | 1.97 | 1.73 | 1.97 | 1.80 | 1.80 | 1.76 | 1.87 |
| 20 | 1.29 | 1.38 | 1.14 | 1.37 | 1.28 | 1.31 | 1.21 | 1.40 |
| 40 | 0.88 | 0.88 | 0.61 | 0.88 | 0.84 | 0.86 | 0.81 | 0.99 |
| 80 | 0.54 | 0.59 | 0.05 | 0.53 | 0.51 | 0.54 | 0.46 | 0.71 |

What matters, in order:

1. **Whether the spread reverts fast.** The Sharpe falls from 2.3 to 0.5 as the half-life goes from 5 to 80 sessions. No execution choice comes close to this.
2. **The 20-session cap (the proposal's).** It costs a little at short half-lives and destroys the strategy at long ones: Sharpe 0.54 -> 0.05 at half-life 80, because it forces exits before the spread has had time to come back. Use a stop and no cap, or a cap of several half-lives.
3. **Next-close fills.** Same-close fills are not executable (the signal uses that close). The delay costs about 20% of the Sharpe at half-life 5, 8-10% at 10, 4-7% at 20, and nothing beyond.
4. **Exit at the centre** beats Bertram's opposite band at short half-lives (+13% at half-life 5) and is neutral at long ones.
5. **Window length.** With constant parameters the 504-day window earns 93-99% of the oracle's P&L up to half-life 20 and 87-89% at 40; the 252-day window gives up 2-8 points more up to half-life 20, and much more beyond (75-79% at half-life 40, 43-66% at 80).
6. **No effect:** max-return vs max-Sharpe band (at these costs they are almost the same band), and moving vs frozen exits (also found on the cracks on 21 October).

## 3. A moving centre, and the posterior gate (E2)

Half-life 20, cost 0.1 s, 100 paths of 8 trading years per world, past data only, next-close fills. Sharpe, median over paths:

| Policy | fixed centre | drift 0.03 s/day | drift 0.1 s/day | jumps of 2 s | random walk |
|---|---|---|---|---|---|
| oracle (knows today's centre) | 1.34 | 1.38 | 1.04 | 1.21 | does not trade |
| **moving-centre MCMC, plug-in** | **1.32** | **1.24** | **0.69** | **0.67** | -0.08 |
| constant-centre window (252 days) | 1.17 | 1.17 | 0.61 | 0.54 | -0.07 |
| z = 2 (252 days) | 1.13 | 1.18 | 0.58 | 0.54 | -0.11 |
| moving-centre gate, p0 = 0.8 | 1.18 | 1.09 | 0.51 | 0.41 | -0.28 |
| moving-centre gate, p0 = 0.9 | 0.91 | 0.78 | 0.35 | 0.29 | -0.25 |

The plug-in uses the posterior mean of today's centre and the median s. The gate trades only when the plug-in signals AND the posterior probability that the price is really beyond the band is at least p0.

- **The moving-centre plug-in is the best feasible policy in every world that reverts.** Paired against it, the constant-centre window loses 2.2-7.1 SE and z = 2 loses 1.6-5.4 SE. In the fixed world most of its edge is its longer window (500 vs 252 days; compare E1); where the centre moves it also tracks better (centre error 0.77 vs 0.85 s with drift 0.1, 0.81 vs 0.90 s with jumps).
- **The gate fails the pre-registered rule.** Its Sharpe is lower than the plug-in's in every world (4-15 SE), because it throws away good trades with the bad. The reason is visible in the posterior: even when the centre is truly fixed, the moving-centre model is unsure of today's centre by 0.85 s (1 sd), wider than the band itself (0.52 s), so "confidently beyond the band" is rare.
- **The gate's one use is abstention.** On a random walk it trades 0.1 times a year instead of 1.7 and loses 0.05 s a year instead of 0.35 s; a quarter of paths lose money instead of two-thirds. Its Sharpe looks worse only because it is computed on a handful of trades.
- **When the centre really moves, every feasible method gets about 50-60% of the oracle's P&L** (2.7 vs 4.4-5.1 s a year). Knowing the centre exactly is worth a lot; no estimator gets close. This repeats the October finding with the new sampler and honest execution.
- At cost 0.02 s the ranking is the same.
- The filtered centre's 90% interval covered the truth 97-99% of the time: conservative, as expected when the truth (no drift) sits at the edge of a prior that allows drift.

## 4. When the spread stops reverting (E3)

Half-life 10, cost 0.1 s, 100 paths. At day 1500 the spread turns into a random walk with the same daily volatility; in the control world it keeps reverting. P&L in s units; the 1000 trading days before the break earn about 36.

| Policy | control: Sharpe | control: P&L, last 1500 days | break: P&L in the 1500 days after | break: days until it stands aside (median) |
|---|---|---|---|---|
| window plug-in, no switch | 1.72 | 55.8 | -3.35 (SE 1.46) | never |
| K1: posterior P(half-life > 60) > 0.5 | 1.72 | 55.8 | -3.02 | 161, but it resumes whenever a random-walk window looks reverting (aside 30% of days) |
| K2: last 10 shadow trades net < 0 | 1.72 | 55.8 | -1.93 | 570; 24% of paths never |
| K3: drawdown > 2 annual P&L sds, stop for good | 1.72 | 55.8 | -0.94 | 634; 18% of paths never |
| moving-centre plug-in | 1.79 | 57.5 | -2.22 | never |
| **moving-centre gate, p0 = 0.8** | **1.84** | 53.0 | **-0.05 (SE 0.61)** | built in |
| oracle (stops at the break) | 1.86 | 60.1 | +0.10 | 0 |

- **No false alarms.** In the control world no switch fired (K1 once, briefly, on 1 path of 100). At half-life 10 a working strategy does not string together losing runs long enough to trip them.
- **A dead spread bleeds slowly, it does not crash.** -3.35 s over six years (costs and stop-outs) against about +9 s a year while it worked. The danger is years of small losses that look like an ordinary drawdown.
- **The simple switches are slow.** They take 160-630 days to react, and K2 and K3 never react on a fifth of paths. Of the three, the drawdown stop saves the most.
- **The moving-centre gate is the best kill switch.** After the break it loses essentially nothing, because the posterior of today's centre widens and "confidently beyond the band" stops happening. In the control world it gives up 8% of the P&L (53.0 vs 57.5) at a slightly higher Sharpe.
- **Read together with E2:** at half-life 20 the gate cost Sharpe in every world that reverts; at half-life 10 it does not (October's design map found the same). The gate is insurance: it costs while reversion is moderate and pays when reversion dies.

## 5. What a live track record looks like (E4)

The same runs, read as a trader would see them: the base rule with the 504-day window, eight years.

| Half-life | cost / s | Sharpe (10th-90th percentile over paths) | losing years | worst drawdown, in annual P&L sds (90th pct) | years of live trading to reach t = 2 |
|---|---|---|---|---|---|
| 5 | 0.1 | 2.29 (2.00-2.58) | 0% | 0.49 (0.58) | 0.8 |
| 10 | 0.1 | 1.81 (1.53-2.07) | 0% | 0.62 (0.77) | 1.2 |
| 20 | 0.1 | 1.29 (1.01-1.62) | 1% | 0.82 (1.00) | 2.4 |
| 40 | 0.1 | 0.88 (0.59-1.19) | 9% | 1.11 (1.34) | 5.2 |
| 80 | 0.1 | 0.54 (0.27-0.89) | 22% | 1.45 (1.96) | 13.6 |

These are upper bounds. The spread here is a perfect OU whose parameters never change, which no real spread is. Even so:

- At half-life 40 one year in eleven loses money, and confirming the edge takes five years.
- Trades are few: about 4.5 a year per spread at half-life 20, 2.5 at half-life 40. A track record builds slowly.
- Size the position so that a drawdown of twice the annual P&L sd is survivable; the 90th percentile above reaches 1.3-2.0 at half-lives 40-80.

## 6. The cracks, development data 2010-17 (R1-R3)

The same engine and estimators on the held fixed-delivery contract (`scripts/13_dev_crack.py`). The panel is cut at 2017-12-31 on load.

**R1, model-free: does a stretch come back?** The slope of the next-20-session change on the deviation from the contract's own trailing 252-session mean, both in trailing-sd units:

| | slope (bootstrap SE by contract) | an OU around that mean would give: half-life 20 / 40 / 80 |
|---|---|---|
| gasoline crack (96 contracts, 1995 days) | +0.001 (0.088) | -0.50 / -0.29 / -0.16 |
| distillate crack (94 contracts, 1943 days) | +0.142 (0.079) | -0.50 / -0.29 / -0.16 |

Nothing comes back. A half-life of 40 or less is rejected by 3.3 SE (gasoline) and 5.5 SE (distillate); even 80 is rejected for distillate (3.8 SE), though not for gasoline (1.8 SE). Distillate leans toward continuation.

**R2, the verified posterior at each month-end** (median over 96 months; 500-session windows):

| | half-life: median (10th-90th pct) | P(half-life < 20) | permanent share w | today's centre, sd / s | cost / s | constant-centre model: half-life, P(no reversion) |
|---|---|---|---|---|---|---|
| gasoline | 81 (11-834) | 0.20 | 0.38 | 1.6 | 0.026 | 33, 0.06 |
| distillate | 216 (18-1222) | 0.11 | 0.57 | 1.7 | 0.020 | 40, 0.07 |

- The moving-centre posterior says what R1 says: a large share of every day's move is permanent, and any reversion is slow and poorly identified. Against the simulated worlds in section 1, distillate (w 0.57, half-life 216) looks like a random walk (0.64, 272), and gasoline (0.38, 81) sits between a strongly drifting centre and a random walk.
- The constant-centre model, on the same data, reports a half-life of 33-40 sessions with only a 6-7% chance of no reversion. That is the false confidence October predicted: a constant-centre fit reads a wandering centre as reversion.
- Costs are not the problem (cost / s ~ 0.02); the absence of reversion is.

**R3, backtest 2010-17**, $/bbl per bundle (1000 bbl), net of $0.05, next-session fills:

| Policy | gasoline: net (trades) | distillate: net (trades) | both: net, Sharpe, t |
|---|---|---|---|
| z = 2 | -44.4 (45) | -14.7 (38) | -59.1, -0.45, -1.26 |
| window plug-in | -66.0 (91) | -3.0 (82) | -69.0, -0.45, -1.28 |
| moving-centre plug-in | -27.7 (122) | -24.3 (89) | -52.0, -0.34, -0.97 |
| moving-centre gate 0.8 | -7.8 (20) | -10.4 (9) | -18.2, -0.39, -1.11 |
| moving-centre gate 0.9 | +6.1 (3) | -1.0 (5) | +5.1, +0.23, +0.66 |

The pre-registered rule (a policy needs t > 2 in both cracks) is not met by anything, so the October conclusion stands: no tradable reversion. The pattern is E2's random-walk column: the plug-ins lose a little every year, the gates mostly abstain. Gate 0.9's +5.1 is 8 trades.

## 7. What to do with real money

The research answer first: **on fixed-delivery crack futures at daily frequency, don't.** The traded contract is close to a martingale (October's Fama result, R1 here), the verified posterior says most daily moves are permanent, and every policy loses on 2010-17 net of costs. A better estimator cannot create reversion that is not in the price.

For Bertram bands on anything else, this is the order of work the evidence supports:

1. **Qualify the instrument on development data, before any modelling.**
   - The model-free slope (R1) must be clearly negative, in two separate periods. If it is zero, stop there.
   - The moving-centre posterior must look like a reverting spread, not a random walk: w near 0.1 or below, and most of the half-life mass under ~20 sessions (table in section 1).
   - Cost below about 0.3 x sqrt(2) x s per round trip and a half-life under about 20 sessions (October's design map). Outside that region even the oracle barely earns.
2. **Estimation.** The moving-centre MCMC plug-in on a 500-day window: posterior mean of today's centre, median s. Refit (h, s, q) every ~20 sessions, filter the centre daily, and check R-hat <= 1.03 and ESS >= 400 at every refit.
3. **Rules.**
   - Max-Sharpe band (at low cost the max-return band is the same).
   - A stop about 3 s beyond the band, and **no 20-session cap**.
   - Exit at the centre if the half-life is under ~10, otherwise at the opposite band.
   - When setting expectations, assume next-close fills; any delay costs up to 20% of the Sharpe at short half-lives.
4. **Expectations.** Even a perfect OU with a 20-session half-life gives one spread a Sharpe of about 1.3 and about 4.5 trades a year. Telling that from luck takes about 2.4 years live, 5 years at half-life 40. A few months of paper trading checks the execution, not the edge.
5. **Sizing.** Size each spread so that a drawdown of twice its annual P&L sd is survivable (90th-percentile drawdowns reach 1.0-2.0 annual sds even on a perfect OU), and start at a fraction of that.
6. **Insurance.**
   - Run the moving-centre gate (p0 = 0.8) alongside the plug-in: as the live policy if the half-life is short (around 10 or less), otherwise as a monitor. When it stops agreeing with the plug-in for months, reversion has probably gone.
   - A drawdown stop at 2 annual sds is the next best switch. It costs nothing while the strategy works, but it takes a year or more to fire.
   - Keep paper-trading every signal you do not take, so you can see what you are missing.
7. **One-shot validation before money.** The frozen spec on 2018-20, run once. Decide beforehand whether you want the pooled 2018-25 reading (FRAMEWORK section 4). After tonight the expected outcome on the cracks is a fail.

The same qualification (R1 slope, posterior w and half-life, cost / s) can be run on the pairs in your Alpaca paper book with the functions in `scripts/13_dev_crack.py`.

## 8. Corrections to what I reported yesterday

- **Stages 6 and 7 filled at the close that triggered the signal.** That is optimistic: about 20% too high a Sharpe at half-life 5, 4-7% at 20. The comparisons between priors and windows stand, since every policy had the same advantage.
- **Stage 8 had not converged** (max R-hat 2.58). Rerun with the fixed sampler: section 1.
- **On Kalman filters.** Today's centre comes out of the same forward pass that integrates the path. For this model that arithmetic is a Kalman filter; we never had to set one up, and the inference is MCMC on (h, s, q) as you wanted.

## 9. Files and how to rerun

| What | Where | Time |
|---|---|---|
| Estimators: OnlineOU, GridOU, PathMCMC, grid check, R-hat, ESS | `src/project/online.py` | |
| Trading engine and estimator feeds | `src/project/simtrade.py` | |
| Exactness tests | `tests/test_online.py` | ~10 s |
| Simulation-based calibration | `scripts/09_check_sampler.py` | ~5 min |
| E1 + E4 execution map | `scripts/10_execution_map.py` | ~1 min |
| E2 moving centre and the gate | `scripts/11_moving_centre_trading.py` | ~15 min on a free machine |
| E3 reversion dies, kill switches | `scripts/12_reversion_dies.py` | ~10 min |
| R1-R3 development data | `scripts/13_dev_crack.py` | ~10 min |
| Stage 8 rerun (centre-path coverage) | `scripts/08_moving_centre.py` | ~3 min |

Nothing is committed; you review and push.
