# Bertram (2010): replication, and his optimal bands traded with estimated parameters

We reproduce W. K. Bertram, *Analytic solutions for optimal statistical arbitrage trading* (Physica A 389, 2010).
Then we trade his optimal bands on futures butterflies, with the OU parameters **estimated** (an MCMC posterior)
instead of assumed known. The benchmark is the same rule driven by a maximum-likelihood fit. Equation, table and
figure numbers follow the 2009 version of the paper (SSRN 1505073).

**Team.** Jay Patel (jnp2168), Hjalmar Levander (hdl2117). IEOR 4576, Data-Driven Methods in Finance.

> **The market data used by this repository comes from the `futspread` package. This package requires access to WRDS.** For more detials, see the repo at https://github.com/DataDrivenMethods/futspread

---

## Setup

Use Python 3.12. pip install gets every package at the version we used. The futures part also needs the course's public futspread package (we used commit 80d9ead) and a WRDS login to download its data. However, any commit should work. 

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
mkdir -p ~/course && git clone https://github.com/DataDrivenMethods/futspread ~/course/futspread
export PYTHONPATH=~/course
```

- `PYTHONPATH`: the folder that **contains** the `futspread/` clone (here `~/course`), not the clone itself.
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
| 3 | `make extend` | `04_extend.py`: parts A-H of the extension, every table and figure used | ~2 h the first time (estimate), ~1 min after |
| | `make test` | 152 tests: Bertram's tables value by value, the OU check, MCMC, every trading rule, no look-ahead (below) | ~1 min |

### Settings

All main settings are in `configs/config.yaml`, already set to the values behind our results. To pull the crack-spread
data, set `data.wrds_user` to your WRDS login.

| Section | What it controls |
|---|---|
| `replication` | Bertram checks: half-lives, bands, costs, simulation size |
| `extension` | Simulated-path and crack-spread tests |
| `data` | WRDS login and crack-spread data |
| `flies` | Trading strategy: fly selection, MCMC, entry and exit, position size, costs, margin |
| `report` | What the results cover: periods, sensitivity ranges, leverage shown |

The main strategy settings:

| Setting | Value | Meaning |
|---|---|---|
| `rule.vote` | 0.5 | Enter if at least 50% of MCMC draws agree |
| `rule.keep` | 0.8 | Fill only if 80% of the edge is left |
| `book.W` | 0.05 | Each trade is 5% of the book |
| `book.lev` | 10 | Maximum leverage (results are shown scaled to 40x) |
| `cost.per_side` | 0.00025 | 2.5 bp per side |

To try a different value without editing the file:
`python -m project.futures.engine --start 2011 --end 2017 --set vote=0.6`

## Performance dashboard

```bash
make sim START=2018 END=2025
```

This runs the engine from the data, not from saved books, on any years (here the held-out 2018-25), for MCMC and MLE
side by side at 40x leverage. The 40x leverage does not impact the sharpe, rather it is simply a multiplier to make the portfolio grow at about 15-20% year over year based on in-sample data. While it runs, one line shows the date, equity, open
positions and trades. At the end it prints a risk report for each book (max drawdown and its dates, worst day, peak
leverage, margin used, margin calls, worst trades), the results table, the results by year and the MLE - MCMC Sharpe
difference with both intervals, and saves this figure (`results/extension/figures/run_2018-2025.png`):

![2018-25: equity, drawdown, leverage and margin, MCMC and MLE](results/extension/figures/run_2018-2025.png)

It takes about 17 minutes and gives the published numbers: Sharpe 0.77 and 0.82, 391 and 508 trades, max drawdown
20.2% and 15.2%, final equity $1,795,640 and $1,855,834 (`tables/C_results.csv`). Other periods and settings: see
[Run a new simulation](#run-a-new-simulation).

---

## Where to find each result

Files are in `results/extension/` unless noted. Rerun a part with `python scripts/04_extend.py <part>`.

| Result | Part | Files |
|---|---|---|
| **Replication of Bertram (2010)** | `make replicate` | `results/replication/` |
| **Main result:** MCMC vs MLE, all periods | C | `tables/C_results.csv`, `figures/C_equity_oos.png` |
| Out-of-sample results by year | C | `tables/C_by_year_oos.csv`, `figures/C_by_year_oos.png` |
| Is the difference significant? | C | `tables/C_differences.csv` |
| Effect of higher trading costs | E | `tables/E_costs.csv`, `figures/E_costs.png` |
| What caused the two major drawdowns | F | `tables/F_drawdowns.csv`, `figures/F_drawdown_*.png` |
| How the settings were chosen | D | `tables/D_*.csv`, `figures/D_sensitivity.png` |
| Trade details, 2001-17 | G | `tables/G_*.csv`, `figures/G_*.png` |
| Stop loss and equal-risk sizing (not used) | H | `tables/H_exploratory.csv`, `figures/H_sizing_by_year.png` |
| Simulated OU paths | A | `tables/A_simulated.csv`, `figures/A_simulated.png` |
| Crack spreads, 2010-17 | B | `tables/B_crack_dev.csv`, `figures/B_crack_equity.png` |


## Run a new simulation

Example of commands to run new simulations are
```bash
python -m project.futures.engine --start 2014 --end 2016
python -m project.futures.engine --start 2018 --end 2020 --method mcmc,mle0 --lev 40
python -m project.futures.engine --start 2011 --end 2017 --set vote=0.6 slip=1
```

- `--start`, `--end`: years whose fly contracts expire in the run, inside 2000-2017 or inside 2018-2025.
- `--method`: any of `mcmc`, `mle`, `mle0` (default `mcmc,mle`).
- `--lev`: show the book at this leverage (below).
- `--set KEY=VALUE`: change any setting of `configs/config.yaml`, section `flies:`, e.g. `vote`, `W`, `keep`, `slip`.

The rest: `k` (MLE band multiple), `delta`, `cap` (max sessions in a trade), `stop` (stop loss: exit once X moves
against the trade by `stop` x its distance to mu), `size=risk risk=...` (equal daily risk per trade), `part`, `lots`,
`capital`, `cost`, `margin` (`none`, `gross_pct`, `span`), `draws`.
For example, the stop loss of slide 15: `--start 2018 --end 2025 --method mcmc --lev 40 --set stop=2`.

These additional settings were used to analyze the engine and in attempts to improve it. However, they came short of providing
improved results and are hence not used in the final model.
  
The run prints a risk report, a results table for each book, the results by year and the MLE - MCMC Sharpe difference.
It saves a figure (equity, drawdown, leverage, margin) to `results/extension/figures/run_<years>.png`. From Python,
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
  - **MLE, no beta** (`mle0`): a plain AR(1) fit, the original benchmark. The beta-aware MLE was added later
    as a fairness check: it gives the benchmark the same model, so the comparison isolates posterior against point
    estimate. It is post hoc, and labelled so.

**Time-varying volatility (our own specification, motivated by Zhang 2020).** The OU shock size scales as r^beta,
where r is the fly's recent absolute change relative to its longer-run level, and beta is estimated with the other
parameters. Zhang (2020) lets a spread's shock size depend on the spread's level; tying it to recent moves, in the
r^beta form, is ours. This was **not part of the original proposal**. We kept it because it made the flies behave more
like an OU process: calm and volatile stretches no longer distort the band. Its benefit is mixed: the MLE book with
beta against the one without has Sharpe 0.82 vs 0.61 out of sample, but 1.70 vs 1.85 in validation.

**How the settings were chosen.** The vote (0.5) and the size per trade (5%) were chosen on 2000-10 only
(`tables/D_vote.csv`, `tables/D_size.csv`): the vote is the top of a flat plateau (0.4-0.6), and the size is a
trade-off between return and Sharpe, not an optimum. The three execution settings (fill only if 80% of the edge is
left, the half-tick allowance, no time cap) were set on 2011-17 before the freeze; `tables/D_execution.csv` reruns
each one there (post hoc), and none moves. Every table is in the extension walkthrough, under "How the settings were
chosen".

**Leverage is not part of the strategy.** The strategy is a low-return, low-volatility book: each trade earns a few
basis points, so at 10x maximum leverage (about 5x used on average) it returns a few percent a year. Leverage only
scales how much is traded. The presentation shows every book at 40x (every position x 4) so that returns look like a
fund's (about 10% volatility a year). Sharpe ratios, t-statistics, win rates and the trades themselves are identical at
any leverage. **Read the Sharpe ratios; the leverage can be ignored.** `report.lev` in the config sets it.

---

## Results

Sharpe ratios of daily returns, annualised, with no risk-free rate (futures P&L is already an excess return). 90%
intervals: moving block bootstrap (Künsch 1989), 21-day blocks. Return and drawdown at 40x. `tables/C_results.csv` has
every row.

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

- **The strategy earns out of sample, about half its validation Sharpe.** Profit comes from the trades that revert;
  losses from the few that never do and are closed before expiry. Lean hogs carry much of the profit, and one cocoa
  episode (2023-24) is the deepest drawdown.
- **MCMC vs MLE: no significant difference.** MLE - MCMC Sharpe out of sample: +0.05, 90% interval [-0.79, +0.89]
  with each book bootstrapped on its own and [-0.50, +0.60] paired (the same blocks for both books). For MLE no beta
  it is -0.17, [-0.99, +0.63] and [-0.52, +0.22] (`tables/C_differences.csv`). The posterior's value is
  abstention: it trades less and earns more per trade.
- **Costs.** Bertram's band already pays 2.5 bp per side. Extra slippage on top of that: out of sample, Sharpe stays
  positive up to 1.5 ticks per contract per side for MCMC (MLE 1.4, MLE no beta 1.2); in validation up to 2.6-2.8 ticks
  (`tables/E_costs.csv`).
- **2018-25 is the held-out period.** The entry and exit rule was fixed before any 2018+ result was seen (see Data
  discipline). It is one book from a single $1M start; the by-year rows are in `tables/C_by_year_oos.csv`.

### Exploratory (not in the frozen rule): no benefit

As mentioned, multiple different strategies and methods were used to try and improve the engine.
Part H tries two changes after seeing the out-of-sample drawdowns. Neither helped, so neither is in the rule.

| Change | Period | Sharpe, frozen -> changed | Return / yr | Max DD |
|---|---|---|---|---|
| Stop loss: exit once X moves against the trade by 2x its distance to mu | 2018-25 | 0.77 -> 0.64 | 7.4% -> 5.4% | 20.2% -> 16.9% |
| Equal-risk sizing: each trade sized to the same typical daily $ move, not the same notional | 2023-24 (the cocoa drawdown) | 0.05 -> -0.51 | 0.0% -> -6.8% | 21.9% -> 26.3% |

The stop cuts the drawdown a little but gives up more return; equal-risk sizing makes the worst stretch worse.
`tables/H_exploratory.csv`.

Two more changes were tried on 2018-25 and their code later removed, so they cannot be rerun from this repo:
re-picking the flies every January, and pausing a market after losses. For the MCMC book neither beat the frozen rule
(results in the extension walkthrough).

---

## Tests

`make test` runs 152 tests, each aimed at one claim in this README. 140 use simulated data only. The other 12 are
skipped when their input is missing: 5 call futspread (`test_select.py`, `test_universe.py`) and 7 read the WRDS
crack data from `make data` (`test_data.py`). With neither, pytest reports "140 passed, 9 skipped": it counts each
of the two futspread files as one skip.

| What is tested | Tests | File |
|---|---|---|
| Every value printed in Bertram's Tables 1-2, to his five digits | 72 | `test_bertram_tables.py` |
| Bertram's formulas against simulation (cycle time, its variance, return), m* solved three ways, OU simulation | 14 | `test_bertram.py` |
| The OU check: a random walk is rejected, a fast OU is accepted, and why a simulated null is needed | 4 | `test_select.py` |
| MCMC draws match the exact posterior; MCMC and MLE recover simulated parameters; the two MLE benchmarks agree | 9 | `test_mcmc.py` |
| The trading rule: the 50% vote, the MLE band, the 80% fill rule, exit only once X reaches the centre (or at the end), the cost, the size | 16 | `test_rules.py` |
| No look-ahead in the futures engine, for every book and option; stop loss; position log adds up | 8 | `test_engine_lookahead.py` |
| Margin: no call on flat prices, a call and the cut after a shock | 6 | `test_margin.py` |
| 40x scaling leaves Sharpe and the trades unchanged | 4 | `test_scale.py` |
| Statistics behind the slides: Sharpe interval, Sharpe difference (both intervals), break-even cost, drawdowns | 6 | `test_statistics.py` |
| Parts A-B: no look-ahead, next-session fills, costs, the proposal's gate, the crack-spread data | 12 | `test_no_lookahead.py`, `test_backtest.py`, `test_data.py` |
| Every market has a tick size | 1 | `test_universe.py` |

---

## Data discipline

- **No look-ahead.** A decision at close t trades at close t+1. `tests/test_engine_lookahead.py` changes all data
  after a date and checks that no earlier decision changes, for each book and option.
- **Train / validation / test.**
  - 2000-10, train: the flies, the vote and the trade size were chosen here.
  - 2011-17, validation: three execution settings were chosen here (keep 80%, the half-tick allowance, no time cap),
    in studies run before the freeze. The freeze record notes that the keep study's period was not recorded.
    `tables/D_execution.csv` reruns each setting on 2011-17. The flies were not chosen here. Validation results are
    therefore optimistic.
  - 2018-25, held out: the entry and exit rule was written down before any 2018+ result was seen (`report/freeze/`).
    It was first committed on 2026-12-13 (commit `6977155`), after the first 2018-20 run's margin check (below).
- **Every run is counted.** `report/trial_log.csv` is the list of runs from our research log, as written: 281 on real
  data, 96 on simulated data.
  - 2000-17: 166 runs when the pass criteria were written (`report/freeze/expectations.md` takes its N from this log),
    202 by the primary held-out run on 2026-12-13, and 40 after it, each labelled. The freeze's addendum notes the
    rise; its sensitivity rows go up to N = 236.
  - Held-out data, 2018-25: 39 runs. Every setting they tried is listed in the extension walkthrough.
  - Not in the log: part D's execution sweep (2011-17) and two held-out runs, marked in that list.

  The out-of-sample Sharpe is the honest number; the in-sample ones are optimistic.
- **Pass criteria, written before the held-out run** (`report/freeze/expectations.md`), judged on MCMC, for 2011-17
  and for the first part of the held-out run, 2018-20:

  | Criterion | 2011-17 | 2018-20 |
  |---|---|---|
  | 1. Sharpe above the expected Sharpe, deflated for 166 trials (Bailey and López de Prado 2014), minus 2 standard errors: -0.93 over 7 years, -1.33 over 3 | 1.74, pass | 0.97, pass |
  | 2. HAC t of the mean daily return above 2 (Newey and West 1987, lag 21) | 5.24, pass | 2.05, pass |
  | 3. Still profitable at +1 tick per leg per side: mean net bp per trade > 0 and Sharpe > 0 | 10.8 bp, Sharpe 1.10, pass | 7.8 bp, Sharpe 0.51, pass |
  | 4. No margin call when the margin is 10% of gross notional (added 2026-12-13, before the run; 2018-20 only) | - | 8 calls in the original run, fail |
  | 4b, post hoc: no margin call under exchange-style (SPAN) margin | 0 calls | 0 calls, pass |

  Rows 1, 2 and 4b are `tables/C_results.csv` (periods `validation` and `registered`). Row 3 is
  `tables/D_execution.csv` for 2011-17, and for 2018-20
  `python -m project.futures.engine --start 2018 --end 2020 --method mcmc --set slip=1`. With
  `--set margin=gross_pct` the same engine has 3 margin calls (April 2020); the original run had 8, before new trades
  were sized net of their entry cost. For information, the benchmark (MLE, no beta) has Sharpe 0.86 and HAC t 1.94 on
  2018-20. `report/freeze/` is kept as it was written: its file names and command-line flags are those of the code at
  the time.
- **Post hoc, labelled.** After criterion 4 failed, the 10%-of-gross margin rule, which ignores that a fly's legs
  offset, was replaced by SPAN margin. In the same change new trades were sized net of their entry cost (a small change
  to sizing). The beta-aware MLE benchmark and part H also came after a look at out-of-sample results. None of these
  changed when a trade is entered or exited.
- **Every other setting run on held-out data** is listed, with its result, in the extension walkthrough ("Every run
  on held-out data"): the secondary run, a vote sweep, the stop loss, equal-risk sizing, re-picking the flies and
  pausing markets. All but the secondary run came after a look at out-of-sample results. Two results favour other
  choices: on 2018-20 a vote of 0.4 scored higher than the frozen 0.5 (Sharpe 1.28 against 0.97), and in the
  secondary run the plain MLE book beat MCMC (1.15 against 0.62).
- **Registered but not reported.** The freeze also registered an equivalence test, trade-level clustered errors, a
  sector split, results without dairy and more drawdown statistics, which this repo does not report, and 20-session
  bootstrap blocks where we use 21. The full list is in the extension walkthrough.

---

## Replication feedback, answered

| Comment | What we did | Where |
|---|---|---|
| T3 variance gap at wide bands (207.1 vs 196.9) not discussed | Bootstrap standard errors for every T3 cell (the trade length is heavy-tailed, so the Gaussian error bar is too small), and the cell rerun with 25x the trades: 196.3 ± 0.7 against the formula's 196.9. The original 207.1 was one unlucky seed. | `report/replication_walkthrough.md` (Trade length), `results/replication/tables/T3*.csv` |
| Dependencies unpinned | Every dependency pinned; Python 3.12.3 | `pyproject.toml` |
| (praised) 114 tests | 105 of them tested `src/ouspread/`, which was removed with it; the 9 replication tests are unchanged, and tests of code we still use were kept or rewritten. Now 152 targeted tests, above | `tests/` |
| Second package `src/ouspread/`; 55 exploratory scripts in `notebooks/` | One package, `src/project/`. The exploratory scripts are removed | `src/project/` |
| Bertram formulas implemented twice, no agreement test | One implementation (`models.py`), which the futures engine calls. A test checks that two independent routes to the return agree | `tests/test_bertram.py::test_return_mean_is_the_rate_for_symmetric_bands` |

---

## Proposal vs what we delivered

- **Market.** The proposal traded gasoline and distillate crack spreads. Those are part B (2010-17). There were too few
  trades to tell the methods apart, so the main test moved to futures butterflies, which give hundreds of trades.
- **Benchmarks.** The proposal's running-average z = 2 rule (as in Gatev et al. 2006) and the MLE plug-in are compared
  with the MCMC rules on simulated OU paths (part A) and on the cracks (part B). The futures book uses the MLE
  benchmark.
- **The proposal's noise gate** (enter only if the posterior spread of the band is small) is part A's "MCMC gate". On
  the futures it is replaced by the vote, which uses the whole posterior.
- **Beyond the proposal.** Time-varying volatility (Zhang 2020), above.

---

## Walkthrough

- Replication: `report/replication_walkthrough.md`.
- Extension, starting from its objective: `report/extension_walkthrough.md`.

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
tests/                     152 tests (see Tests)
results/                   replication/ and extension/, each tables/ and figures/ (map above)
report/                    the two walkthroughs (replication, extension), freeze/ (the rule as frozen),
                           trial_log.csv (every run, from our research log)
```

---

## Known limitations

- **Universe.** Liquid delivery months and the market list are fixed on data up to 2017.
- **Concentration.** A few markets (lean hogs, cocoa) drive much of the P&L and the drawdowns.
- **Band and exit.** Bertram's band is optimal for a trade from -m to +m. We exit at the centre mu, so our band is
  not exactly optimal for our exit. Reason for this is that Bertram does not assume an expiration time. Early testing
  reveals that there is not enough time to move a distance of 2m in most of the trades.
- **Sample.** Eight out-of-sample years give a Sharpe interval of about ±0.6: the strategy is distinguishable from
  zero out of sample, MCMC from MLE is not.

## References

- Bailey, D. H., and López de Prado, M. (2014). The deflated Sharpe ratio: correcting for selection bias, backtest
  overfitting, and non-normality. *Journal of Portfolio Management*, 40(5), 94-107.
- Bertram, W. K. (2010). Analytic solutions for optimal statistical arbitrage trading. *Physica A*, 389(11), 2234-2243.
- Gatev, E., Goetzmann, W. N., and Rouwenhorst, K. G. (2006). Pairs trading: performance of a relative-value arbitrage
  rule. *Review of Financial Studies*, 19(3), 797-827.
- Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. *Annals of Statistics*,
  17(3), 1217-1241.
- Newey, W. K., and West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation
  consistent covariance matrix. *Econometrica*, 55(3), 703-708.
- Zhang, G. (2020). Pairs Trading with Nonlinear and Non-Gaussian State Space Models. arXiv preprint arXiv:2005.09794.
