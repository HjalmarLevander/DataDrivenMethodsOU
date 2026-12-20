# Bertram (2010): replication, and his optimal bands traded with estimated parameters

We reproduce W. K. Bertram, *Analytic solutions for optimal statistical arbitrage trading* (Physica A 389, 2010).
Then we trade his optimal bands on futures butterflies, with the OU parameters **estimated** (an MCMC posterior)
instead of assumed known. The benchmark is the same rule driven by a maximum-likelihood fit. Equation, table and
figure numbers follow the 2009 version of the paper (SSRN 1505073).

**Team.** Jay Patel (jnp2168), Hjalmar Levander (hdl2117). IEOR 4576, Data-Driven Methods in Finance.

> **The futures part needs the course's `futspread` package and its data.** This can be found at the following repo: https://github.com/DataDrivenMethods/futspread

---

## Setup

Python 3.12.3. Every dependency is pinned in `pyproject.toml`, and `futspread` to the commit every futures result was
produced with (`3c70e43`).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
mkdir -p ~/course && git clone https://github.com/DataDrivenMethods/futspread ~/course/futspread
git -C ~/course/futspread checkout 3c70e43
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
| 3 | `make extend` | `04_extend.py`: parts A-H of the extension, every table and figure in the presentation | ~2 h the first time (estimate), ~1 min after |
| | `make test` | 151 tests: Bertram's tables value by value, the OU check, MCMC, every trading rule, no look-ahead (below) | ~1 min |

`make extend` runs 55 engine books once and saves each one in `results/extension/runs/`. A second run reads them
back. `python scripts/04_extend.py C` reruns part C alone. After changing the engine, `make clean-runs` deletes the
saved books. Every seed and parameter is in `configs/config.yaml`, so every run is deterministic. The first-run time
is an estimate: 1.5 h was measured from a fresh clone before part D's 11 execution runs were added, and each of those
takes about 14 minutes, 4 at a time.

---

## Where each slide comes from

All outputs are in `results/`. Every file can be deleted and regenerated (`make clean`, then `make all`).

| Slide | Content | Part | Files (`results/extension/`) |
|---|---|---|---|
| 2-4 | Bertram's model, the replication | `make replicate` | `results/replication/` (T1-T6, F0-F9, B1-B5) |
| 6, 16 | validation 2011-17: MCMC vs MLE | C | `tables/C_results.csv`, `figures/C_by_year_validation.png`, `figures/C_equity_validation.png` |
| 7 | vote and trade size, 2000-10 only | D | `tables/D_vote.csv`, `tables/D_size.csv`, `figures/D_sensitivity.png` |
| 8, 9, 11 | out of sample 2018-25: Sharpe with 90% interval, by year | C | `tables/C_results.csv`, `figures/C_by_year_oos.png`, `figures/C_by_year_oos_mcmc.png`, `figures/C_equity_oos.png` |
| 10 | the two major drawdowns (lean hogs 2021, cocoa 2023-24), by market | F | `tables/F_drawdowns.csv`, `figures/F_drawdown_1.png`, `figures/F_drawdown_2.png` |
| 12 | costs: +0 to +3 ticks of slippage | E | `tables/E_costs.csv`, `figures/E_costs.png` |
| 13 | MLE minus MCMC, with its 90% interval | C | `tables/C_differences.csv` |
| 15 | exploratory: stop loss, equal-risk sizing | H | `tables/H_exploratory.csv`, `figures/H_sizing_by_year.png` |
| 17-20 | appendix: trades of 2001-17 (win rate, exits, years, markets) | G | `tables/G_*.csv`, `figures/G_*.png` |
| - | the proposal's policies on simulated OU paths | A | `tables/A_simulated.csv`, `figures/A_simulated.png` |
| - | gasoline and distillate crack spreads, 2010-17 (needs `make data`) | B | `tables/B_crack_dev.csv`, `figures/B_crack_equity.png` |
| - | the execution settings (fill rule, slippage allowance, time cap), 2011-17 only | D | `tables/D_execution.csv` |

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

**How the settings were chosen.** On 2000-10 only (training data), with `python scripts/04_extend.py D`
(`tables/D_vote.csv`, `tables/D_size.csv`, 10x book):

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

**The three execution settings** (fill only if 80% of the edge is left, the half-tick allowance, no time cap) were set
on 2011-17 (validation data) before the freeze. The same command reruns each one there, one setting changed at a time,
and prints the value with the highest Sharpe (`tables/D_execution.csv`, MCMC, 10x book). This sweep was added after the
held-out run (post hoc) and changes nothing: the rule keeps its frozen values.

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
- **MCMC vs MLE: no significant difference.** MLE - MCMC Sharpe out of sample: +0.05 [-0.79, +0.89]; for MLE no beta
  it is -0.17 [-0.99, +0.63] (90% intervals, each book block-bootstrapped on its own, `tables/C_differences.csv`). The
  posterior's value is abstention: it trades less and earns more per trade.
- **Costs.** Bertram's band already pays 2.5 bp per side. Extra slippage on top of that: out of sample, Sharpe stays
  positive up to 1.5 ticks per contract per side for MCMC (MLE 1.4, MLE no beta 1.2); in validation up to 2.6-2.8 ticks
  (`tables/E_costs.csv`).
- **2018-25 is the held-out period.** The entry and exit rule was fixed before any 2018+ result was seen (see Data
  discipline). It is one book from a single $1M start; the by-year rows are in `tables/C_by_year_oos.csv`.

### Exploratory (not in the frozen rule): no benefit

Part H tries two changes after seeing the out-of-sample drawdowns. Neither helped, so neither is in the rule.

| Change | Period | Sharpe, frozen -> changed | Return / yr | Max DD |
|---|---|---|---|---|
| Stop loss: exit once X moves against the trade by 2x its distance to mu | 2018-25 | 0.77 -> 0.64 | 7.4% -> 5.4% | 20.2% -> 16.9% |
| Equal-risk sizing: each trade sized to the same typical daily $ move, not the same notional | 2023-24 (the cocoa drawdown) | 0.05 -> -0.51 | 0.0% -> -6.8% | 21.9% -> 26.3% |

The stop cuts the drawdown a little but gives up more return; equal-risk sizing makes the worst stretch worse.
`tables/H_exploratory.csv`.

Two more changes were tried on 2018-25 and their code later removed, so they cannot be rerun from this repo:
re-picking the flies every January, and pausing a market after losses. For the MCMC book neither beat the frozen rule
(results under Data discipline).

---

## Tests

`make test` runs 151 tests, each aimed at one claim in this README. 139 use simulated data only. The other 12 are
skipped when their input is missing: 5 call futspread (`test_select.py`, `test_universe.py`) and 7 read the WRDS
crack data from `make data` (`test_data.py`). With neither, pytest reports "139 passed, 9 skipped": it counts each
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
| Statistics behind the slides: Sharpe interval, Sharpe difference, break-even cost, drawdowns | 5 | `test_statistics.py` |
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
  - Held-out data, 2018-25: 39 runs. Every setting they tried is listed below.
  - Not in the log: part D's execution sweep (2011-17) and two held-out runs, marked below.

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
- **Every other setting run on held-out data**, besides the frozen rule, its two benchmarks, the criteria above and the
  slippage costs. All but the secondary run came after a look at out-of-sample results. Sharpe of the MCMC book unless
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

- **Registered but not reported.** The freeze also registered analyses that this repo does not report:
  - MCMC against MLE: an equivalence test (TOST at ±3 bp per trade, two-way clustered errors) and a timing check on
    matched pairs of trades. We report the Sharpe difference with its 90% interval instead.
  - Trade-level errors clustered two ways, with an effective N for each group of trades.
  - A split by sector; every headline number without dairy; the fly table's rank correlation with 2000-10.
  - The five deepest drawdowns, the longest time under water and the worst month (we report the two on slide 10; the
    engine's risk report prints the worst day and the worst trades); costs at +0.5 tick (we report 0 to 3).
  - The block bootstrap uses 21-session blocks, not the 20 registered.

---

## Checkpoint 1 feedback, answered

| Comment | What we did | Where |
|---|---|---|
| T3 variance gap at wide bands (207.1 vs 196.9) not discussed | Bootstrap standard errors for every T3 cell (the trade length is heavy-tailed, so the Gaussian error bar is too small), and the cell rerun with 25x the trades: 196.3 ± 0.7 against the formula's 196.9. The original 207.1 was one unlucky seed. | `report/replication_walkthrough.md` (Trade length), `results/replication/tables/T3*.csv` |
| Dependencies unpinned | Every dependency pinned; Python 3.12.3 | `pyproject.toml` |
| (praised) 114 tests | 105 of them tested `src/ouspread/`, which was removed with it; the 9 replication tests are unchanged, and tests of code we still use were kept or rewritten. Now 151 targeted tests, above | `tests/` |
| Second package `src/ouspread/`; 55 exploratory scripts in `notebooks/` | One package, `src/project/`. The exploratory scripts are removed | `src/project/` |
| Bertram formulas implemented twice, no agreement test | One implementation (`models.py`), which the futures engine calls. A test checks that two independent routes to the return agree | `tests/test_bertram.py::test_return_mean_is_the_rate_for_symmetric_bands` |

---

## Proposal vs what we delivered

The original proposal is `report/proposal.pdf`.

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
tests/                     151 tests (see Tests)
results/                   replication/ and extension/, each tables/ and figures/ (map above)
report/                    the proposal, the two walkthroughs (replication, extension), freeze/ (the rule as frozen),
                           trial_log.csv (every run, from our research log)
```

---

## Known limitations

- **Fills.** Settlement prices stand in for fills shortly before the close.
- **Universe.** Liquid delivery months and the market list are fixed on data up to 2017.
- **Concentration.** A few markets (lean hogs, cocoa) drive much of the P&L and the drawdowns.
- **Band and exit.** Bertram's band is optimal for a trade from -m to +m. We exit at the centre mu, so our band is
  not exactly optimal for our exit.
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
