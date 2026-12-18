# Bertram (2010): replication, and his optimal bands traded with estimated parameters

We reproduce W. K. Bertram, *Analytic solutions for optimal statistical arbitrage trading* (Physica A 389, 2010).
Then we trade his optimal bands on futures butterflies, with the OU parameters **estimated** (an MCMC posterior)
instead of assumed known. The benchmark is the same rule driven by a maximum-likelihood fit. Equation, table and
figure numbers follow the 2009 version of the paper (SSRN 1505073).

**Team.** Jay Patel (jnp2168), Hjalmar Levander (hdl2117). IEOR 4576, Data-Driven Methods in Finance.

> **The futures part needs the course's `futspread` package and its data.** `futspread` is not on PyPI. Put the folder
> that contains `futspread/` on `PYTHONPATH` (setup below). Without it, the replication and part A still run. Parts C-H
> of the extension, everything in the presentation after the replication, need it.

---

## Setup

Python 3.12.3. Every dependency is pinned in `pyproject.toml`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
export PYTHONPATH=/path/to/DataDrivenMethodInFinance
```

- `PYTHONPATH`: the folder that **contains** the `futspread/` package (the course repository).
- **Futures data**: `futspread` reads it from `~/futspread_data`; set `FUTSPREAD_ROOT` if it lives elsewhere. To pull it
  from WRDS: `python -m futspread download --username <your WRDS login>` (WRDS Datastream futures, `tr_ds_fut`).
- **Crack-spread data** (part B only): `make data` pulls it from WRDS Datastream. Set `data.wrds_user` in
  `configs/config.yaml`, or point `data.local_cache` at a local copy.
- **No data is committed.** WRDS data is licensed: `data/` is in `.gitignore`.

---

## Reproduce everything: one command

```bash
make all
```

| Step | Command | What it does | Time (10-core laptop) |
|---|---|---|---|
| 1 | `make data` | `01_get_data.py`, `02_build_dataset.py`: WRDS crack contracts into `data/raw/`, the spread panels into `data/processed/` (part B only) | ~5 min |
| 2 | `make replicate` | `03_replicate.py`: Bertram's tables and figures, each checked against simulation | ~25 min |
| 3 | `make extend` | `04_extend.py`: parts A-H of the extension, every table and figure in the presentation | ~1.5 h the first time, ~1 min after |
| | `make test` | formulas, MLE and MCMC recovery, statistics, margin, scaling, no look-ahead | ~5 min |

`make extend` runs about 45 engine books once and saves each one in `results/extension/runs/`. A second run reads them
back. `python scripts/04_extend.py C` reruns part C alone. After changing the engine, `make clean-runs` deletes the
saved books. Every seed and parameter is in `configs/config.yaml`, so every run is deterministic.

---

## Where each slide comes from

All outputs are in `results/`; `results/README.md` describes each file.

| Slide | Content | Part | Files (`results/extension/`) |
|---|---|---|---|
| 2-4 | Bertram's model, the replication | `make replicate` | `results/replication/` (T1-T6, F0-F9, B1-B5) |
| 6, 16 | validation 2011-17: MCMC vs MLE | C | `tables/C_results.csv`, `figures/C_by_year_validation.png`, `figures/C_equity_validation.png` |
| 7 | vote and trade size, 2000-10 only | D | `tables/D_vote.csv`, `tables/D_size.csv`, `figures/D_sensitivity.png` |
| 8, 9, 11 | out of sample 2018-25: Sharpe with 90% interval, by year | C | `tables/C_results.csv`, `figures/C_by_year_oos.png`, `figures/C_by_year_oos_mcmc.png`, `figures/C_equity_oos.png` |
| 10 | the two deepest drawdowns, by market | F | `tables/F_drawdowns.csv`, `figures/F_drawdown_1.png`, `figures/F_drawdown_2.png` |
| 12 | costs: +0 to +3 ticks of slippage | E | `tables/E_costs.csv`, `figures/E_costs.png` |
| 13 | MCMC minus MLE, paired | C | `tables/C_differences.csv` |
| 15 | exploratory: stop loss, equal-risk sizing | H | `tables/H_exploratory.csv`, `figures/H_sizing_by_year.png` |
| 17-20 | appendix: trades of 2001-17 (win rate, exits, years, markets) | G | `tables/G_*.csv`, `figures/G_*.png` |

---

## Run a new simulation

```bash
python -m project.futures.engine --start 2014 --end 2016
python -m project.futures.engine --start 2018 --end 2020 --method mcmc,mle0 --lev 40
python -m project.futures.engine --start 2011 --end 2017 --set vote=0.6 slip=1
```

- `--start`, `--end`: years whose fly contracts expire in the run, inside 2000-2017 or inside 2018-2025.
- `--method`: any of `mcmc`, `mle`, `mle0` (default `mcmc,mle`).
- `--lev`: show the book at this leverage (below).
- `--set KEY=VALUE`: change any setting of `configs/config.yaml`, section `flies:`, e.g. `vote`, `W`, `keep`, `slip`.

The run prints a risk report, a results table for each book, the results by year and the MCMC - MLE paired Sharpe. It
saves a figure (equity, drawdown, leverage, margin) to `results/extension/figures/run_<years>.png`. From Python,
`from project.futures.engine import run; r = run(2014, 2016)` gives each book's summary, daily P&L, trades and
positions.

---

## Method

**Replication.** Bertram's paper is analytic. It gives the expected length of a trading cycle of an OU spread traded
between bands -m and +m, and the band m* that maximises return per unit time (or the Sharpe ratio) net of a fixed
cost. We evaluate his formulas, solve for m* three independent ways, and check every formula against simulated
first-passage times. Write-up: `report/replication_walkthrough.md`.

**Extension.** We drop the assumption that the OU parameters are known.

- **What we trade.** A butterfly is X = P(month 1) - 2 P(month 2) + P(month 3), on three consecutive liquid delivery
  months of one commodity. It is neutral to the price level and to the slope of the curve. What remains is
  curvature, the part most plausibly mean reverting.
- **Which flies.** 189 candidate flies across 34 markets. A fly may trade only if its earlier data reject a random walk
  (AR(1) test against its own simulated random walks, p < 0.001). Selected on 2000-10: 100 flies, traded 2000-17.
  Selected on data up to 2017: 104 flies, traded 2018-25. No P&L is used to select.
- **Signal (MCMC).** Each fly carries 500 Metropolis-Hastings draws of its OU parameters, updated at every close. Each
  draw gives a Bertram band. If at least 50% of the draws put X beyond its band, the fly is sold (or bought).
- **Execution.** Fill at the next close, only if 80% of the edge is still there. Exit when X returns to the centre mu,
  or 2 sessions before first notice. Cost: 2.5 bp of each leg's notional per side. The band also allows for half a
  tick of slippage.
- **Book.** $1M. Each trade is 5% of the full book; gross leverage at most 10x; fills at most 10% of the thinnest
  leg's volume; whole contracts; exchange-style (SPAN) margin, checked at every close.
- **Benchmarks.** The same rule driven by a single maximum-likelihood estimate:
  - **MLE** (the presentation's benchmark): the same model as MCMC, time-varying volatility included, fitted by
    maximum likelihood.
  - **MLE, no beta** (`mle0`): a plain AR(1) fit. This was the registered benchmark of the 2018-20 test. The
    beta-aware MLE was added after that test as a fairness check: it gives the benchmark the same model, so the
    comparison isolates posterior against point estimate. It is post hoc, and labelled so.

**Time-varying volatility (Zhang 2020).** The OU shock size scales as r^beta, where r is the fly's recent absolute
change relative to its longer-run level, and beta is estimated with the other parameters. This was **not part of the
original proposal**. We kept it because it made the flies behave more like an OU process: calm and volatile stretches
no longer distort the band. It goes somewhat beyond what we set out to do.

**Why 40x leverage.** The book is built at 10x maximum gross leverage, where it averages about 5x and returns a few
percent a year. The presentation shows every book at 40x, every position times 4, only so that growth looks like a
fund's (about 10% volatility a year). Sharpe ratios, t-statistics, win rates and the trades themselves are the same at
any leverage. **Read the Sharpe ratios; the leverage can be ignored.** `report.lev` in the config sets it.

---

## Results

Sharpe ratios of daily returns, annualised, with no risk-free rate (futures P&L is already an excess return). 90%
intervals: moving block bootstrap, 21-day blocks. Return and drawdown at 40x. `tables/C_results.csv` has every row.

| Period | Book | Trades | Sharpe [90% CI] | Return / yr | Max DD | HAC t |
|---|---|---|---|---|---|---|
| 2000-10, train (in sample) | MCMC | 805 | 2.24 [1.82, 2.63] | 23.9% | 8.7% | 8.12 |
|  | MLE | 908 | 2.15 [1.76, 2.51] | 23.0% | 7.0% | 8.37 |
|  | MLE, no β | 917 | 2.04 [1.62, 2.45] | 21.5% | 10.6% | 7.67 |
| 2011-17, validation | MCMC | 388 | 1.74 [1.19, 2.30] | 17.3% | 8.7% | 5.24 |
|  | MLE | 454 | 1.70 [1.16, 2.25] | 17.7% | 9.2% | 5.20 |
|  | MLE, no β | 472 | 1.85 [1.34, 2.39] | 18.5% | 8.7% | 5.61 |
| **2018-25, out of sample** | **MCMC** | **391** | **0.77 [0.20, 1.39]** | **7.4%** | **20.2%** | **2.16** |
|  | MLE | 508 | 0.82 [0.26, 1.39] | 7.8% | 15.2% | 2.39 |
|  | MLE, no β | 533 | 0.61 [0.08, 1.17] | 5.8% | 22.0% | 1.83 |
| 2018-20, registered test | MCMC | 97 | 0.97 [0.19, 1.78] | 9.1% | 9.3% | 2.05 |
|  | MLE | 140 | 1.02 [0.17, 1.95] | 11.4% | 9.8% | 1.97 |
|  | MLE, no β | 148 | 0.86 [0.15, 1.69] | 9.5% | 9.8% | 1.94 |

- **The strategy earns out of sample, about half its validation Sharpe.** Profit comes from the trades that revert;
  losses from the few that never do and are closed before expiry. Lean hogs carry much of the profit, and one cocoa
  episode (2023-24) is the deepest drawdown.
- **MCMC vs MLE: no significant difference.** MCMC - MLE Sharpe out of sample: -0.05 [-0.60, +0.50]; against MLE no beta: +0.17 [-0.22, +0.52] (90% paired block bootstrap, `tables/C_differences.csv`). The posterior's value is abstention: it trades less and earns
  more per trade.
- **Costs.** Bertram's band already pays 2.5 bp per side. Extra slippage on top of that: out of sample, Sharpe stays
  positive up to 1.5 ticks per contract per side for MCMC (MLE 1.4, MLE no beta 1.2); in validation up to 2.6-2.8 ticks
  (`tables/E_costs.csv`).
- **The registered 2018-20 test** (MCMC, criteria in `report/freeze/expectations.md`): Sharpe above the -2 SE bound,
  pass; HAC t > 2, pass (2.05); positive at +1 tick, pass; zero margin calls under the registered 10%-of-gross rule,
  **fail**. That rule ignores that a fly's legs offset; SPAN margin was added afterwards, labelled post hoc, with 0
  calls.
- **2018-25 is the held-out period.** The rule and criteria were frozen before any of it was used
  (`report/freeze/`). It is one book from a single $1M start; the by-year rows are in `tables/C_by_year_oos.csv`.

### Exploratory (not in the frozen rule): no benefit

Part H tries two changes after seeing the out-of-sample drawdowns. Neither helped, so neither is in the rule.

| Change | Period | Sharpe, frozen -> changed | Return / yr | Max DD |
|---|---|---|---|---|
| Stop loss: exit once X moves against the trade by 2x its distance to mu | 2018-25 | 0.77 -> 0.64 | 7.4% -> 5.4% | 20.2% -> 16.9% |
| Equal-risk sizing: each trade sized to the same typical daily $ move, not the same notional | 2023-24 (the cocoa drawdown) | 0.05 -> -0.51 | 0.0% -> -6.8% | 21.9% -> 26.3% |

The stop cuts the drawdown a little but gives up more return; equal-risk sizing makes the worst stretch worse.
`tables/H_exploratory.csv`.

---

## Data discipline

- **No look-ahead.** A decision at close t trades at close t+1. `tests/test_engine_lookahead.py` changes all data
  after a date and checks that no earlier decision changes, for each book and option.
- **Train / validation / test.**
  - 2000-10, train: the flies, the vote and the trade size were chosen here.
  - 2011-17, validation: three execution settings were chosen here (keep 80%, the half-tick allowance, no time cap).
    The flies were not. Validation results are therefore optimistic.
  - 2018-25, held out: the rule was frozen and committed before it was run (`report/freeze/`). 2018-20 was the
    first registered window inside it.
- **Everything tried is counted.** 166 configurations were tried on real data before the test, and the expected Sharpe
  is deflated for them (`report/freeze/expectations.md`). Every decision and deviation is dated in
  `report/research_log/DECISIONS.md`.
- **Post hoc, labelled.** SPAN margin, the beta-aware MLE benchmark and part H came after a look at out-of-sample
  results. None changed the MCMC rule.

---

## Checkpoint 1 feedback, answered

| Comment | What we did | Where |
|---|---|---|
| T3 variance gap at wide bands (207.1 vs 196.9) not discussed | Bootstrap standard errors for every T3 cell (the trade length is heavy-tailed, so the Gaussian error bar is too small), and the cell rerun with 25x the trades: 196.3 ± 0.7 against the formula's 196.9. The original 207.1 was one unlucky seed. | `report/replication_walkthrough.md` (Trade length), `results/replication/tables/T3*.csv` |
| Dependencies unpinned | Every dependency pinned; Python 3.12.3 | `pyproject.toml` |
| Second package `src/ouspread/`; 55 exploratory scripts in `notebooks/` | One package, `src/project/`. The exploratory scripts are removed; their findings are in the research log | `src/project/`, `report/research_log/DECISIONS.md` |
| Bertram formulas implemented twice, no agreement test | One implementation (`models.py`), which the futures engine calls. A test checks that two independent routes to the return agree | `tests/test_bertram.py::test_return_mean_is_the_rate_for_symmetric_bands` |

---

## Proposal vs what we delivered

The original proposal is `report/research_log/proposal.pdf`.

- **Market.** The proposal traded gasoline and distillate crack spreads. Those are part B (2010-17). There were too few
  trades to tell the methods apart, so the main test moved to futures butterflies, which give hundreds of trades.
- **Benchmarks.** The proposal's running-average z = 2 rule (Gatev-style) and the MLE plug-in are compared with the
  MCMC rules on simulated OU paths (part A) and on the cracks (part B). The futures book uses the MLE benchmark.
- **The proposal's noise gate** (enter only if the posterior spread of the band is small) is part A's "MCMC gate". On
  the futures it is replaced by the vote, which uses the whole posterior.
- **Beyond the proposal.** Time-varying volatility (Zhang 2020), above.

---

## Walkthrough of the extension

The aim of this project is to see if we can estimate the unknown variables that Bertram assumes to be known, and trade based on them.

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

---

## Layout

```
configs/config.yaml        every parameter and seed; flies: is the futures book, report: what the slides show
scripts/                   thin entry points, run in order
  01_get_data.py             WRDS crack contracts -> data/raw/
  02_build_dataset.py        crack-spread panels -> data/processed/
  03_replicate.py            the replication -> results/replication/
  04_extend.py               the extension, parts A-H -> results/extension/
src/project/               all logic
  paths.py, data.py          folders; the crack-spread data
  models.py                  Bertram's formulas (m*, cycle time, return), OU simulation, MLE
  features.py                entry signals (the proposal's posterior gate)
  replication.py             the checks behind tables T1-T6
  extension.py               parts A and B (simulated OU, crack spreads)
  evaluation.py              backtest of A and B; Sharpe, HAC t, bootstrap intervals, break-even, drawdowns
  plotting.py                every figure
  futures/                   parts C-H: universe, select, mcmc, engine, runs, deck (see its __init__.py)
notebooks/                 exploration only (none committed)
tests/                     formulas, MLE and MCMC recovery, statistics, margin, scaling, no look-ahead
results/                   replication/ and extension/, each tables/ and figures/ (map in results/README.md)
report/                    replication write-up, frozen test specifications (freeze/), research log
```

---

## Known limitations

- **Fills.** Settlement prices stand in for fills shortly before the close.
- **Universe.** Liquid delivery months and the market list are fixed on data up to 2017.
- **Concentration.** A few markets (lean hogs, cocoa) drive much of the P&L and the drawdowns.
- **Sample.** Eight out-of-sample years give a Sharpe interval of about ±0.6: the strategy is distinguishable from
  zero out of sample, MCMC from MLE is not.
