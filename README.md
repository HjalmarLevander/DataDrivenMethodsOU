# Bertram (2010) replication and an MCMC extension on futures butterflies

Reproduces W. K. Bertram, *Analytic solutions for optimal statistical arbitrage trading* (Physica A 389, 2010), then
trades his optimal bands on futures butterflies with the OU parameters estimated by MCMC instead of assumed known.
Equation, table and figure numbers follow the 2009 version of the paper (SSRN 1505073).

Jay Patel (jnp2168), Hjalmar Levander (hdl2117). IEOR 4576, Data-Driven Methods in Finance.

---

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
export PYTHONPATH=/path/to/DataDrivenMethodInFinance

make replicate
make extend
make test
python -m project.futures.engine --start 2018 --end 2020
```

`PYTHONPATH` points at the folder that contains the course's `futspread/` package; it is only needed for the futures
book (part C). If the futspread data is not in `~/futspread_data`, also set `FUTSPREAD_ROOT`. On Windows, activate
with `.venv\Scripts\activate`.

---

## Reproduce the results

| Command | Reproduces | Time | Output |
|---|---|---|---|
| `make replicate` | Stage 1: Bertram's tables 1-2 and figures 1-5, checked against simulation | ~25 min | `results/replication/` |
| `make extend` | Stage 2: A simulated OU, B crack spreads, C the futures books 2000-10 and 2011-17, P the presentation up to 2017 | ~1.5 h | `results/extension/` |
| `make oos` | Part P for 2018-20, 2018-25 and 2021-25 too (P1-P6, incl. the post-hoc P5 and P6c) | ~1.5 h more | `results/extension/presentation/` |
| `make reselect` | Post hoc: annual fly re-selection vs the frozen list, 2018-25 (`report/annual_reselection.md`) | ~1 h | `results/extension/` (E_) |
| `python -m project.futures.engine --start 2018 --end 2020` | the 2018-20 out-of-sample test, trade for trade | ~7 min | terminal + figure |
| `make test` | formula checks, MCMC parameter recovery, margin, look-ahead | ~5 min | terminal |
| `make all` | data, replicate and extend (needs WRDS access for part B) | ~2 h | |

`python scripts/04_extend.py C` runs part C alone. Engine runs are saved in `results/extension/runs/` and reused, so a
second `make extend` or `make oos` takes minutes; `make clean-runs` after changing the engine. Times are for a 10-core
laptop. Every output file is listed in `results/README.md`. All parameters and seeds are in `configs/config.yaml`, so every
run is deterministic.

---

## Run your own simulation

Give the years. Everything else is optional and defaults to the settings behind the reported results
(`configs/config.yaml`, section `flies:`).

```bash
python -m project.futures.engine --start 2011 --end 2017
python -m project.futures.engine --start 2014 --end 2014 --method mcmc
python -m project.futures.engine --start 2011 --end 2017 --lev 40
python -m project.futures.engine --start 2013 --end 2015 --vote 0.6 --slip 1
```

or from Python:

```python
from project.futures.engine import run
r = run(2013, 2015, method="mcmc", lev=40)
r["mcmc"]["summary"], r["mcmc"]["daily"], r["mcmc"]["trades"]
```

A run shows its progress, prints a risk report and a results table for each book, and saves a figure (equity,
drawdown, leverage, margin) to `results/extension/figures/run_<years>.png`.

| Option | Meaning | Default |
|---|---|---|
| `--start`, `--end` | years whose fly contracts expire in the run; 2000-2017 or 2018-2025 | 2011, 2017 |
| `--method` | `mcmc`, `mle` or `both` | `both` |
| `--markets` | only these markets, e.g. `LE,HE,GF` (a quick test) | all |
| `--lev` | maximum gross leverage: every position x lev / 10. Sharpe is unchanged; return, risk and margin scale (40 gives about 10% volatility) | 10 |
| `--W` | size of one trade, as a share of the maximum book | 0.05 |
| `--vote` | MCMC: share of posterior draws beyond Bertram's band needed to enter | 0.5 |
| `--k` | MLE: enter when the distance from the centre is at least k x band | 1.0 |
| `--keep` | fill next day only if this share of the edge remains | 0.8 |
| `--slip` | extra cost, ticks per contract per side (1 = the cost stress test) | 0 |
| `--margin` | `none`, `gross_pct` or `span` (exchange-style) | `span` |
| `--save NAME`, `-v 1` | write trades and daily P&L to CSV; print every trade | off |

`python -m project.futures.engine --help` lists the rest (`--capital`, `--part`, `--lots`, `--cap`, `--delta`,
`--cost`, `--draws`, `--plot`).

**Leverage.** Each trade is 5% of a full book, and a full book is 10x the account, so up to about 20 trades are open
at once (on an average day about 9, so average leverage is about 5x). `--lev L` multiplies every position by L / 10:
same trades, same Sharpe, L / 10 times the return and risk. Above about `--lev 30`, some positions would exceed 10% of
their market's daily volume, so read large values as "the strategy at that risk", not as a book that could be filled.

**Years.** 2000-2017 trade the flies selected on 2000-10. Runs from 2018 use the same test refit on data up to 2017,
built automatically the first time. A run cannot span 2017 and 2018. 2026 is refused: most series end in April 2026.

---

## Method

**Stage 1, replication.** Bertram's paper is analytic: the expected cycle time of an OU spread traded between bands
-m and +m, and the band m* that maximises return per unit time (or the Sharpe ratio) net of a fixed cost. We evaluate
his formulas, solve for m* three independent ways, and check everything against simulated first-passage times.
Write-up: `report/replication_walkthrough.md`.

**Stage 2, extension.** We drop the assumption that the OU parameters are known.

- **What we trade.** Butterflies X = P(month 1) - 2 P(month 2) + P(month 3) on three consecutive liquid delivery
  months of one commodity, 34 markets. A fly is neutral to the price level and the slope of the curve; what remains,
  curvature, is the part most plausibly mean reverting.
- **Selection.** A fly is traded only if it rejects a random walk (pooled AR(1) test, p < 0.001 against its own
  simulated random walks) on data before the trading period: 100 of 189 flies on 2000-10. No P&L is used.
- **Signal.** At each close, 500 Metropolis-Hastings draws of (kappa, mu, sigma) give 500 Bertram bands. If at least
  50% of draws put X beyond its band, the fly is sold (or bought).
- **Execution.** Fill at the next close only if 80% of the edge remains. Exit when X returns to the centre mu, or
  2 sessions before first notice. Cost: 2.5 bp of each leg's notional per side.
- **Book.** $1M; each trade 5% of the maximum book; gross leverage capped at 10x; fills capped at 10% of the thinnest
  leg's volume; whole contracts; exchange-style margin (99% two-day move per fly).
- **Benchmark.** The same rule driven by the single AR(1) maximum-likelihood estimate.

---

## Results

| Period | Book | Trades | Sharpe | Return / yr | Max DD | Avg leverage | HAC t | Margin calls |
|---|---|---|---|---|---|---|---|---|
| 2000-10, selection (in sample) | MCMC | 805 | 2.24 | 5.5% | 2.2% | 4.7x | 8.12 | 0 |
| | MLE | 917 | 2.04 | 5.0% | 2.7% | 5.6x | 7.67 | 0 |
| 2011-17, validation | MCMC | 388 | 1.74 | 4.1% | 2.2% | 5.6x | 5.24 | 0 |
| | MLE | 472 | 1.85 | 4.4% | 2.2% | 6.3x | 5.61 | 0 |
| **2018-20, out of sample** | **MCMC** | **97** | **0.97** | **2.3%** | **2.4%** | **4.6x** | **2.05** | **0** |
| | MLE | 148 | 0.86 | 2.4% | 2.5% | 6.8x | 1.94 | 0 |

Sharpe uses daily returns, annualised, with no risk-free rate (futures P&L is already an excess return). Tables:
`results/extension/tables/C_books.csv`; figure: `results/extension/figures/C_equity.png`.

- **The strategy earns out of sample, but less than in validation.** Profit comes from trades that revert (99% win
  rate); losses from the ~25% that never revert and are closed before expiry. Lean hogs give ~70% of 2018-20 profit.
- **MCMC vs MLE: no significant difference.** MCMC - MLE Sharpe: +0.20 [+0.02, +0.37] in 2000-10, -0.11 [-0.40, +0.15]
  in 2011-17, +0.12 [-0.45, +0.66] in 2018-20 (90% paired block bootstrap). The posterior's value is abstention: it
  takes 12-34% fewer trades, and the trades it skips earn less.
- **Costs.** At +1 tick per contract per side, Sharpe is 1.10 (2011-17) and 0.51 (2018-20).
- **Leverage and margin.** Loss per $ of gross notional: worst day -0.5%, worst drawdown -1.1% (2018-20), so even a book
  held full at 10x would have lost about 11% at worst. Peak margin use was 3-7% of equity in every period.

**2018-20 against the pre-registered criteria** (MCMC; `report/freeze/expectations.md`): Sharpe above the -2 SE
bound, pass; HAC t > 2, pass (2.05); positive at +1 tick, pass. No margin call under the registered rule (10% of
gross notional): **fail**, 3 small calls. That rule ignores that a fly's legs offset; exchange-style margin was added
after the failure, with 0 calls, and is labelled post hoc.

**2021-25, second holdout.** The futspread data turned out to run to 2026, so 2021-25 was never used. Its rule and
criteria were frozen before any run: `report/freeze/holdout_2021-25.md`.

---

## Data discipline

- **No look-ahead.** A decision at close t trades at close t+1. `tests/test_engine_lookahead.py` changes all data
  after a date and checks that no earlier decision changes.
- **Train / validation / test.** Flies and rule were chosen on 2000-10. 2011-17 is validation, not a clean test:
  three settings (keep 80%, the slippage allowance, no time cap) were chosen on it. 2018-20 is the test, run once on a
  rule frozen beforehand (`report/freeze/`).
- **Everything tried is counted.** 166 configurations were tried on real data; the expected Sharpe is deflated for
  them (`report/freeze/expectations.md`). Every decision and deviation is dated in `report/research_log/DECISIONS.md`.

---

## Layout

```
configs/config.yaml          every parameter and seed; section flies: is the butterfly book
scripts/                     01_get_data, 02_build_dataset, 03_replicate, 04_extend (run in order);
                             05_reselect (post hoc: annual fly re-selection)
src/project/
  models.py                  Bertram's formulas (m*, cycle time), OU simulation, MLE
  replication.py             the checks behind tables T1-T6
  extension.py               parts A and B (simulated OU, crack spreads)
  evaluation.py              Sharpe, HAC t, paired bootstrap, risk report
  plotting.py                all figures
  futures/
    engine.py                the daily $ book: signals, fills, costs, margin; run()
    mcmc.py                  the posterior sampler and the AR(1) MLE
    select.py                the AR(1) fly filter -> data/processed/flies_selected*.csv
    universe.py              markets, flies, liquidity, data loading
    runs.py                  every engine run saved once (results/extension/runs/) and reused by C, D, E and P
    study.py                 part C: the books on 2000-10 and 2011-17
    present.py               part P: the presentation's tables
tests/                       formulas, MCMC recovery, margin, look-ahead
results/                     replication/ and extension/ (tables, figures, presentation): map in results/README.md
report/                      replication write-up, frozen specs (freeze/), research log
```

---

## Known limitations

- **Data.** Not in this repository. Part B needs WRDS Datastream crack-spread data (`make data`, WRDS login or a
  local copy); part C needs the course's `futspread` package and its WRDS futures data. Stage 1 and part A need none.
- **Fills.** Settlement prices stand in for fills shortly before the close.
- **Universe.** Liquid months and the market list are fixed on data up to 2017.
- **Sample.** Three out-of-sample years cannot separate a Sharpe-1 strategy from luck with confidence
  (2 standard errors is about 1.2 Sharpe).
