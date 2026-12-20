# Walkthrough of the extension

The replication is recommended to be read before this document.

## Objective

Bertram (2010) derives the optimal entry band m* for an Ornstein-Uhlenbeck (OU) spread, assuming its parameters are
known. In practice they must be estimated, and the estimates are uncertain. Our question:

> **When the OU parameters are estimated, does trading Bertram's band on the full posterior of the parameters (MCMC)
> do better out of sample, net of costs, than trading it on a single maximum-likelihood estimate (MLE)?
> Further, does Bertram's band create a viable trading strategy?**

- **Test:** futures butterflies, traded 2018-25 (held out), with costs and margin.
- **Measure:** the Sharpe ratio of the daily returns, and the difference MLE - MCMC with a 90% interval.
- **Answer:** no significant difference. Out of sample MCMC has Sharpe 0.77 on 391 trades and MLE 0.82 on 508 trades;
  the difference is +0.05, with a 90% interval of [-0.79, +0.89] resampling each book on its own and [-0.50, +0.60]
  paired (`results/extension/tables/C_results.csv`, `C_differences.csv`). Both books earn money out of sample. The
  posterior trades less and earns more per trade (6.9 against 5.8 bp). The strategy shows promise, but its edge is
  thin: one extra tick of slippage cuts the MCMC Sharpe to 0.28, and it breaks even at about 1.5 ticks
  (`E_costs.csv`). It is also susceptible to large losses in single markets (lean hogs in 2021, cocoa in 2023-24),
  which should be addressed before real implementation.

## The OU model

Before going into how the process works, it is important to understand the math behind it. 

An Ornstein-Uhlenbeck (OU) process is a random process that is pulled back toward a long-run level:

$$dX_t = \kappa (\mu - X_t)\,dt + \sigma\,dW_t$$

- $X_t$ is the spread, here a butterfly.
- $\mu$ is the level it reverts to (the centre, where we exit).
- $\kappa > 0$ is the speed of reversion. The half-life, the time for half of a deviation to disappear, is
  $\ln 2 / \kappa$.
- $\sigma$ is the size of the random shocks, and $W_t$ is a Brownian motion.

In the long run, $X_t$ is normally distributed around $\mu$, with standard deviation $s = \sigma / \sqrt{2\kappa}$.
Bertram's optimal band $m^*$ depends only on $s$ and the trading cost: we enter when $|X_t - \mu| \ge m^*$.

We observe the spread once a day. Sampled daily, an OU process is exactly an AR(1):

$$X_t - \mu = \phi\,(X_{t-1} - \mu) + \sigma_d\,\varepsilon_t, \qquad \phi = e^{-\kappa}, \qquad
\sigma_d = s\sqrt{1 - \phi^2}, \qquad \varepsilon_t \sim N(0, 1)$$

This is the form we estimate: MLE picks the single best $(\kappa, \mu, \sigma)$, and MCMC draws 500 plausible values
of them. Bertram assumes these are known; we have to estimate them.

## How it works

To understand the problem, we must first understand Bertram's assumptions. The first is that the market follows an OU
process. The second is that the variables of this OU process are known and constant. Clearly, the second one is false.
However, we can approach it by estimating the variables.

The natural choice for the estimation is MLE, and it is reasonable. This project attempts to go beyond that using
Markov chain Monte Carlo (MCMC), more specifically the Metropolis-Hastings algorithm.

In short, MCMC is used here as follows. At each point in time, we input:

- the fly's latest close and its history so far in the current contract year;
- a prior from the fly's earlier contract years (counted as 250 sessions);
- the current draw of each of the 500 chains.

Each chain then proposes new values of $\kappa, \mu, \sigma$ ($\beta$ is updated separately on its grid), which
are accepted with probability
$\min\left(1, \frac{p(\text{new} \mid \text{data})}{p(\text{current} \mid \text{data})}\right)$, the ratio of their
posteriors given the historical data. The 500 chains give 500 draws of the parameters.

Now we begin to fit the market. We decided to use butterfly spreads. These spreads are downloaded using the futspread
library, which can be found here: https://github.com/DataDrivenMethods/futspread

The reason for butterfly spreads is that

$$\lim_{d \rightarrow 0} \frac{C(t-d) - 2C(t) + C(t+d)}{d^2} = \frac{d^2C}{dt^2}$$

Hence, we are trading the curvature of the futures curve, which is expected to be mean reverting. Intuitively, it should be
mean reverting, especially since we are only considering commodities, which face shortages, low demand, high demand,
etc. The one problem with trading these assets is the small edge. Of course, a less intuitive mean-reverting pair could
offer larger potential profit. However, since everyone knows these futures are coupled, they won't change too much in
price compared to one another. Still, when we attempted to use cointegration to find strong pairs to trade, we
essentially only captured random matches: at 95% confidence, 100 pairs gave 5 cointegrated assets, which is what chance
alone gives. Further, the investigation showed that these assets stopped being cointegrated the moment our sample ended.

Once these assets are set, MLE is quite simple: pick the best-fit variables and plug them into Bertram's equation. If
Bertram says to trade (the spread is beyond his band), trade. MCMC is more complex: take the 500 MCMC draws, and if 50%
of them agree that you should trade (the spread is beyond the band), trade. The 50% was picked through a sensitivity
analysis on 2000-10 (training data only). To run this analysis, call `python scripts/04_extend.py D`.

From a high level, this is how the entire model works. A large amount of testing, failing, trying new methods, etc. went
into this model. Some of that code is now omitted, as it is not relevant to the user, but some of it is kept. One of
those is crack spreads. In general, we found that the mean reversion of crack spreads is too slow for any meaningful
trading signal. That is, it does mean revert; however, the reversion speed $\kappa$ is so low that there are very few
trades per year, and the edge is not large enough to justify it.

## Time-varying volatility: how and why

**Why.** A constant $\sigma$ means the band has the same width in calm and volatile periods. Our butterflies have
both, and volatile days cluster together. With a constant $\sigma$, the band is too wide in calm periods (we miss
trades) and too narrow in volatile ones (we enter on noise). Zhang (2020) shows that letting the shock size vary
fits spreads better, so we let ours vary too. The intuition is that the market is not a true OU process: the extra
volatility term lets the flies fit an OU model more closely. The evidence on trading is mixed: with $\beta$, the MLE book had a higher Sharpe in training (2.15 vs 2.04) and out of sample (0.82 vs 0.61),
but a lower one in validation (1.70 vs 1.85). This term is not the main focus of the project, so we do not explore
it further. For the wider idea of time-varying shocks in spreads, see Zhang (2020).

**How.** We scale the shock by $r^\beta$:

$$X_t - \mu = \phi\,(X_{t-1} - \mu) + \sigma_d\,r_{t-1}^{\beta}\,\varepsilon_t$$

- $r_t$ is recent volatility over long-run volatility: an exponentially weighted average of $|\Delta X|$ with a
  half-life of 10 sessions, divided by one with a half-life of 125 sessions, limited to $[0.2, 5]$. It uses only data
  up to the close before, so it never looks ahead.
- $r_t > 1$ means the fly has moved more than usual lately, and $r_t < 1$ means less.
- $\beta$ sets how strongly the shock size follows $r_t$. $\beta = 0$ is Bertram's constant-volatility OU, and
  $\beta = 1$ makes it proportional to $r_t$.
- $\beta$ is estimated from the data, not chosen: MCMC samples it from a grid of $-0.5$ to $2$ (prior
  $N(0, 0.5^2)$, which leans toward Bertram's $\beta = 0$), and the MLE benchmark picks the best value on the same
  grid. So if volatility doesn't help, the estimate stays near 0.
- Each day, we use $s\,r_t^\beta$ in place of $s$ in Bertram's band: wider when the fly has been volatile, narrower
  when it has been calm.

## What we took from Zhang (2020)

**What Zhang does.** Zhang (2020) models a spread whose shock size changes over time. In his heteroskedastic models
it depends on the level of the spread, e.g. $g = \sqrt{\theta_0 + \theta_1 x_t^2}$. He fits the model by maximum
likelihood and finds trading bands by simulation.

**What is our own.** We took only the idea that the shock size is not constant. The form $\sigma r_t^\beta$ is ours:
our shock size depends on the fly's recent moves, not on its level. It was **not in our proposal**. We added it during
the project because the flies fit an OU model more closely with it.

**A limitation.** Bertram's band assumes $\sigma$ stays constant for the whole trade, but $r_t$ drifts back toward 1
(half-life of 10 sessions). Using $s\,r_t^\beta$ in his formula each day is therefore an approximation, not an exact
optimum.

## What we tried that is not in the rule

Each of these is an option in the engine, **off by default**, so the reported results use none of them. Each one
we kept is covered by the tests: the look-ahead test runs with the option on, and each has its own test.

**Stop loss** (part H). Exit once the fly moves against the trade by 2x its distance to the centre. It was
tried after seeing the 2018-25 drawdowns. Out of sample (2018-25, MCMC) it cut the drawdown a little and gave up more
return: Sharpe 0.77 to 0.64, return 7.4% to 5.4% a year, max drawdown 20.2% to 16.9%, trades 391 to 431
(`results/extension/tables/H_exploratory.csv`). Not adopted.
Run it: `python -m project.futures.engine --start 2018 --end 2025 --method mcmc --lev 40 --set stop=2`. (about 17 minutes on a 10-core laptop; it prints these numbers)
Test: `tests/test_engine_lookahead.py::test_stop_exits_a_trade_that_runs_away`.

**Equal-risk sizing** (part H). Size each trade to the same typical daily dollar move instead of the same
notional, so a volatile fly gets a smaller position. Tried on 2023-24, the cocoa drawdown. It made the worst stretch
worse: Sharpe 0.05 to -0.51, return 0.0% to -6.8% a year, max drawdown 21.9% to 26.3% (`H_exploratory.csv`). Not
adopted.
Run it: `python -m project.futures.engine --start 2023 --end 2024 --method mcmc --lev 40 --set size=risk risk=0.0013`.
Test: `tests/test_engine_lookahead.py::test_risk_sizing_gives_every_trade_the_same_daily_move`.

**Re-picking the flies every year.** Instead of one list chosen on data up to 2017, rerun the same random-walk test
every January on the data up to then. Tried after seeing the edge fade after 2020, to check whether the list had gone
stale. It did not help: in validation the yearly list did worse than the fixed one, and over 2018-25 it did not restore
the edge (Sharpe 0.65 against 0.77 for MCMC; 0.71 against 0.61 for the plain MLE book). We removed its code, so this
result cannot be rerun from this repo.

**Pausing a market after losses.** Close a market's flies and stop trading it for a year once its losses pass a
limit. It was tried after seeing the 2018-25 drawdowns, on top of the stop loss (2018-25, MCMC, 40x, where the stop
loss alone has Sharpe 0.64). Pausing a market for a year once it lost 2.5% of the book gave Sharpe 0.28 (21 pauses);
after 7.5% it gave 0.57 (2 pauses); a 21-session pause after 7.5% gave 0.66, with a deeper drawdown (19.2% against
16.9%). The pauses closed flies near their worst, usually just before they reverted. We removed its code, so this
result cannot be rerun from this repo.

**Crack spreads** (part B) and **cointegration**: see above. Both are mean reverting too slowly, or not reliably enough,
to trade.

**Earlier models.** Early in the project we built a larger research package (`ouspread`): Kalman and particle filters,
a moving-centre model, the Schwartz model, a scenario simulator and a first backtester, each with its own tests (114
tests at the first checkpoint). None of it is used by the final results, so we removed the code and its tests; every
test of code we still use was kept or rewritten. The old code is in the git history, commit `6977155`.

## How the settings were chosen

The vote and the size per trade were chosen on 2000-10 only (training data), with `python scripts/04_extend.py D`
(`results/extension/tables/D_vote.csv`, `results/extension/tables/D_size.csv`, 10x book):

| Vote (share of draws beyond the band) | 0.3 | 0.4 | **0.5** | 0.6 | 0.7 | 0.8 | 0.9 |
|---|---|---|---|---|---|---|---|
| Sharpe | 1.99 | 2.17 | **2.24** | 2.22 | 2.10 | 1.73 | 1.56 |

| Size per trade (share of the book) | 2.5% | 3.3% | **5%** | 7.5% | 10% | 20% |
|---|---|---|---|---|---|---|
| Sharpe | 2.34 | 2.37 | **2.24** | 2.00 | 1.91 | 1.78 |
| Return / yr | 3.2% | 4.2% | **5.6%** | 7.0% | 7.5% | 9.2% |
| Max drawdown | 1.4% | 1.6% | **2.2%** | 3.0% | 3.5% | 4.4% |

- **The vote, 0.5,** is the top of a flat plateau (0.4-0.6).
- **The size, 5%, is a trade-off, not an optimum.** There is no single best size: a larger size earns more and has a
  lower Sharpe and a deeper drawdown. From 3.3% to 5% the Sharpe drops a little (2.37 to 2.24) and the return rises a
  lot (4.2% to 5.6%); 7.5% would earn more again, but with a clearly larger drop in Sharpe and a deeper drawdown.

The three execution settings (fill only if 80% of the edge is left, the half-tick allowance, no time cap) were set
on 2011-17 (validation data) before the freeze. The same command reruns each one there, one setting changed at a time,
and prints the value with the highest Sharpe (`results/extension/tables/D_execution.csv`, MCMC, 10x book). This sweep
was added after the held-out run (post hoc) and changes nothing: the rule keeps its frozen values.

| Fill only if this share of the edge is left | 0.6 | 0.7 | **0.8** | 0.9 | 1.0 |
|---|---|---|---|---|---|
| Sharpe | 1.77 | 1.77 | **1.74** | 1.69 | 1.61 |

| Slippage allowance in the band (ticks per contract per side) | 0 | **0.5** | 1 |
|---|---|---|---|
| Sharpe, no slippage | 1.84 | **1.74** | 1.56 |
| Sharpe, 1 tick of slippage per contract per side | 1.01 | **1.10** | 1.08 |

| Time cap (sessions in a trade) | 10 | 20 | 40 | **none** |
|---|---|---|---|---|
| Sharpe | 0.57 | 1.56 | 1.65 | **1.74** |

- **No time cap** is clearly best: a cap closes trades before they revert.
- **The fill rule, 80%,** sits on a flat stretch: 0.6 and 0.7 are 0.03 higher, 0.9 and 1.0 lower.
- **The half-tick allowance is insurance against slippage.** With no slippage, no allowance is best (1.84 against
  1.74); when fills are one tick worse, the half tick is best (1.10 against 1.01).
- Any other value can be run, e.g. `python -m project.futures.engine --start 2011 --end 2017 --set keep=0.7`.

## Every run on held-out data

Every setting run on held-out data besides the frozen rule, its two benchmarks, the pass criteria (README, Data
discipline) and the slippage costs. All but the secondary run came after a look at out-of-sample results. Sharpe of the MCMC book unless
noted:

| Setting | Period | Sharpe | Rerun |
|---|---|---|---|
| Secondary run, named in the addendum: the 2000-10 fly list, fractional lots, run on 2026-12-12 | 2018-20 | 0.62; MLE, no beta 1.15 | trial log only |
| Vote 0.3, 0.4, **0.5**, 0.6, 0.7, 0.8, 0.9, for information (0.5 was fixed on 2000-10) | 2018-20 | 0.87, 1.28, **0.97**, 0.68, 0.92, 0.75, 0.25 | `--set vote=0.4` |
| MLE with beta, the fairness check | 2018-25 | MLE 0.82 | `make extend` |
| Stop loss at 2x the distance to mu (part H) | 2018-25 | 0.64 (frozen rule 0.77); MLE, no beta 0.14 (0.61) | `--set stop=2` |
| Equal-risk sizing (part H; not in the log) | 2023-24 | -0.51 (frozen rule 0.05) | `--set size=risk risk=0.0013` |
| Re-picking the flies every January | 2018-25 | 0.65 (frozen rule 0.77); MLE, no beta 0.71 (0.61). With the stop loss: 0.47 (stop loss alone 0.64); MLE, no beta -0.04 (0.14) | code removed |
| Pausing a market, at 40x with the stop loss: for a year once it loses 2.5% of the book (not in the log), for a year after 7.5%, for 21 sessions after 7.5% | 2018-25 | 0.28, 0.57, 0.66 (stop loss alone 0.64) | code removed |
