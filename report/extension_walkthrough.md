# Walkthrough of the extension

## Objective

Bertram (2010) derives the optimal entry band m* for an Ornstein-Uhlenbeck (OU) spread, assuming its parameters are
known. In practice they must be estimated, and the estimates are uncertain. Our question:

> **When the OU parameters are estimated, does trading Bertram's band on the full posterior of the parameters (MCMC)
> do better out of sample, net of costs, than trading it on a single maximum-likelihood estimate (MLE)?**

- **Test:** futures butterflies, traded 2018-25 (held out), with costs and margin.
- **Measure:** the Sharpe ratio of the daily returns, and the paired difference MCMC - MLE with a 90% interval.
- **Answer:** no significant difference. Out of sample MCMC has Sharpe 0.77 on 391 trades and MLE 0.82 on 508 trades;
  the difference is -0.05 [-0.60, +0.50] (`results/extension/tables/C_results.csv`, `C_differences.csv`). Both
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
provide a better fit to the market, allowing us to execute Bertram's method better.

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
