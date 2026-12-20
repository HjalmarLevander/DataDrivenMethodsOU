# Walkthrough of the extension

## Objective

Bertram (2010) derives the optimal entry band m* for an Ornstein-Uhlenbeck (OU) spread, assuming its parameters are
known. In practice they must be estimated, and the estimates are uncertain. Our question:

> **When the OU parameters are estimated, does trading Bertram's band on the full posterior of the parameters (MCMC)
> do better out of sample, net of costs, than trading it on a single maximum-likelihood estimate (MLE)?**

- **Test:** futures butterflies, traded 2018-25 (held out), with costs and margin.
- **Measure:** the Sharpe ratio of the daily returns, and the difference MLE - MCMC with a 90% interval.
- **Answer:** no significant difference. Out of sample MCMC has Sharpe 0.77 on 391 trades and MLE 0.82 on 508 trades;
  the difference is +0.05 [-0.79, +0.89] (`results/extension/tables/C_results.csv`, `C_differences.csv`). Both
  books earn money out of sample. The posterior trades less and earns more per trade (6.9 against 5.8 bp).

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

Each chain then proposes new values of $\kappa, \mu, \sigma, \beta$, which are accepted with probability
$\min\left(1, \frac{p(\text{new} \mid \text{data})}{p(\text{current} \mid \text{data})}\right)$, the ratio of their
posteriors given the historical data. The 500 chains give 500 draws of the parameters.

These parameters may seem non-obvious, and that is because they are. A standard OU process follows
$dX_t = \kappa (\mu - X_t)\,dt + \sigma\,dW_t$. However, inspired by Zhang (2020), we recognize that the market
experiences moments (clusters) of volatility, and that the variables themselves change slowly. Hence we tweak the
function as follows: $dX_t = \kappa (\mu - X_t)\,dt + \sigma r_t^\beta\,dW_t$, where $r_t$ is recent volatility over
long-run volatility (an average of $|\Delta X|$ with a half-life of 10 sessions, over one with a half-life of 125
sessions). Essentially, this lets us incorporate the clustering of volatility by scaling $\sigma$ up when volatility has
been greater than usual. This is not the main focus of the project and is hence not explored in depth. However, it does
provide a better fit to the market, allowing us to execute Bertram's method better. The section *Time-varying volatility
(Zhang 2020)* below explains what we took from Zhang and what is our own.

Now we begin to fit the market. We decided to use butterfly spreads. These spreads are downloaded using the futspread
library, which can be found here: https://github.com/DataDrivenMethods/futspread

The reason for butterfly spreads is that

$$\lim_{d \rightarrow 0} \frac{C(t-d) - 2C(t) + C(t+d)}{d^2} = \frac{d^2C}{dt^2}$$

Hence, we are trading the curvature of the futures curve, which is known to be mean reverting. Intuitively, it should be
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

## Time-varying volatility (Zhang 2020)

**What Zhang does.** Zhang (2020) models a pairs-trading spread as a state-space model. The spread $x_t$ is not observed
directly; it follows $x_{t+1} = f(x_t) + g(x_t)\,\eta_t$, where $f$ sets the mean reversion and $g$ sets the size of
the shocks. In Bertram's OU model $g$ is a constant. Zhang lets it vary: in his heteroskedastic models the shock size
depends on the spread itself (ARCH-type, e.g. $g = \sqrt{\theta_0 + \theta_1 x_t^2}$), so the spread is calmer at
some times and wilder at others. He estimates the model by maximum likelihood with a filter, finds the trading bands by
simulation, and compares them with fixed bands and with Bertram's (2010) rule.

**What we took.** Only the idea: the shock size of a spread is not constant, and a model that lets it move fits better.
Our butterflies have calm stretches and volatile stretches, and with a constant $\sigma$ the band is too wide in the
calm ones and too narrow in the volatile ones.

**We still assume OU.** The fly is still an OU process, and we still trade Bertram's band. Zhang's point is only that
the shock size can change over time, and letting it change makes our flies fit the OU model better. Each day we take
today's volatility level and use it in Bertram's formula: his band depends only on the stationary standard deviation
$s = \sigma / \sqrt{2\kappa}$ and the cost, and we plug in $s\,r_t^\beta$, i.e. we treat $\sigma r_t^\beta$ as
Bertram's $\sigma$ for that day (`src/project/futures/engine.py`, for every MCMC draw and for the MLE book). This makes
Bertram slightly less true: his formula assumes $\sigma$ stays constant for the whole trade, while $r_t$ drifts back
toward 1 (its short average has a half-life of 10 sessions). So the band is a day-by-day approximation, not an exact
optimum. It works in practice, with the mixed evidence below.

**What is our own.** The form $\sigma r_t^\beta$ is our specification, not Zhang's. Our shock size depends on the
fly's recent absolute moves relative to their longer-run level ($r_t$ above), not on the level of the spread. $\beta$
is estimated together with $\kappa, \mu, \sigma$: by MCMC for our book, and by maximum likelihood for the MLE
benchmark. $\beta = 0$ is Bertram's constant-volatility OU. It was **not in our proposal**; we added it during the
project and kept it because the flies behave more like an OU process with it.

**Did it help?** Mixed. Compare the MLE book with $\beta$ against the plain MLE book (`C_results.csv`): Sharpe 0.82 vs
0.61 out of sample (2018-25), but 1.70 vs 1.85 in validation (2011-17). It is not the source of the result, and we do
not claim it is.

## What we tried that is not in the rule

Each of these is an option in the engine, **off by default**, so the reported results use none of them. Each one
we kept is covered by the tests: the look-ahead test runs with the option on, and each has its own test.

**Stop loss** (part H, slide 15). Exit once the fly moves against the trade by 2x its distance to the centre. It was
tried after seeing the 2018-25 drawdowns. Out of sample (2018-25, MCMC) it cut the drawdown a little and gave up more
return: Sharpe 0.77 to 0.64, return 7.4% to 5.4% a year, max drawdown 20.2% to 16.9%, trades 391 to 431
(`results/extension/tables/H_exploratory.csv`). Not adopted.
Run it: `python -m project.futures.engine --start 2018 --end 2025 --method mcmc --lev 40 --set stop=2`. (about 17 minutes on a 10-core laptop; it prints these numbers)
Test: `tests/test_engine_lookahead.py::test_stop_exits_a_trade_that_runs_away`.

**Equal-risk sizing** (part H, slide 15). Size each trade to the same typical daily dollar move instead of the same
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

