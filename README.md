# Bertram (2010) replication and an MCMC extension on futures butterflies

**Paper:** W. K. Bertram (2010), *Analytic solutions for optimal statistical arbitrage trading*, Physica A 389(11), 2234-2243.
Equation, table and figure numbers in this repository follow the 2009 version of the paper (SSRN 1505073).
**Team:** Jay Patel (jnp2168), Hjalmar Levander (hdl2117). IEOR 4576, Data-Driven Methods in Finance.

Bertram's paper is analytic: it derives the expected trade-cycle time of an Ornstein-Uhlenbeck spread traded between
symmetric bands -m and +m, and the band m* that maximises the expected return per unit time net of a fixed cost (and,
in a second version, the Sharpe ratio). It reports no empirical results and assumes the OU parameters are known and
constant. The project has two stages:

1. **Replication.** Reproduce Bertram's results by (1) evaluating his formulas, (2) solving for m* three independent
   ways, and (3) checking the formulas against simulated OU first-passage times.
2. **Extension.** Estimate the OU parameters (kappa, mu, sigma) with MCMC instead of assuming them, and trade Bertram's
   bands from the posterior rather than from a point estimate, on futures butterflies.

## Setup and reproduction

Requirements: Python 3.10 or newer.

```bash
cd DataDrivenMethodsOU
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

# Stage 1: reproduce Bertram (2010) and run the checks (no market data needed; about 8-10 minutes)
python scripts/03_replicate.py       # or: make replicate
pytest -q tests/test_bertram.py tests/test_no_lookahead.py

# Stage 2: the extension, parts A-C (part C needs futspread; requirements below)
export PYTHONPATH=/path/to/DataDrivenMethodInFinance   # the folder that contains futspread/
export FUTSPREAD_ROOT=/path/to/futspread_data          # only if the data is not in ~/futspread_data
python scripts/04_extend.py          # or: make extend; `python scripts/04_extend.py C` runs part C only
pytest                               # or: make test

# Everything: make all  (= data replicate extend)
# A new simulation of the butterfly book: edit configs/config.yaml (section flies), then
python -m project.futures.engine --period test --method both
```

**Part C requires access to `futspread`**, the course's futures data package (written by the instructor, not
included in this repository), and to the WRDS Datastream futures data it reads (`trdstrm`, a WRDS licence is needed).
Point `PYTHONPATH` at the folder containing `futspread/` and `FUTSPREAD_ROOT` at its data folder, as above. Only data
up to 2017-12-31 is read unless the locked 2018-20 test is opened (see Stage 2).

Stage 1 writes `results/replication/tables/T1-T6*.csv` and the figures `F0-F9*.png` and `B1-B5*.png` (Bertram's
Figures 1-5) in `results/replication/figures/` (copies are committed). All parameters and the seed are in
`configs/config.yaml`, so the output is deterministic.

## Stage 2: the extension

**What we trade.** Futures butterflies: for three consecutive delivery months of one commodity,
X_t = P(month 1) - 2 P(month 2) + P(month 3). A fly is neutral to the price level and to a straight-line slope of the
futures curve; what is left is curvature (one month out of line with its neighbours), the part of the curve most
plausibly mean reverting. We model X_t as an OU process, dX = kappa (mu - X) dt + sigma dW.

**Universe.** The 46 futures series of the course's futspread data, minus the four crack instruments and two markets
with no history before 2018: 34 markets. Liquid delivery months only; every three consecutive liquid months make a fly.
A trade needs every leg to trade at least 20 contracts a day (20-day median) and on the signal day.

**Selection** (`src/project/futures/select.py`). Before trading, each fly is tested for mean reversion: a pooled AR(1)
(Dickey-Fuller) regression, with the p-value from 200 of the fly's own simulated random walks. Flies with p < 0.001
are traded. No P&L is used.
- For 2000-10 and 2011-17, the test uses contract years up to 2010: 100 of 189 flies pass (energy 38, grains 28,
  softs 15, metals 10, livestock 8, dairy 1).
- For 2018-20, the same test is refit on all contract years up to 2017 (104 flies, 89 of them shared with the list
  above). This choice was registered before any 2018+ output was seen (`report/freeze/config_frozen.yaml`).

**The daily rule** (`src/project/futures/engine.py`; every setting is in `configs/config.yaml`, section `flies:`).
At each close t:

1. update the posterior of (kappa, mu, sigma): 500 Metropolis-Hastings chains kept through the contract year, a
   running-volatility OU likelihood, and earlier contract years counted as 250 sessions of prior data;
2. for each of the 500 draws, compute Bertram's band m*(s, c), with c = round-trip cost (2.5 bp of each leg's notional
   per side) plus a 0.5-tick slippage allowance;
3. **entry:** if at least 50% of the draws put X_t beyond the band, signal a sale (or purchase) of the fly. The centre
   mu and the edge e_t = |X_t - mu| - c are frozen at t;
4. **fill at close t+1, only if the edge is still there:** e_{t+1} > 0 and e_{t+1} >= 0.8 e_t, else skip the trade;
5. **exit** when X is back at the frozen centre mu (checked at a close, traded at the next), or at the last session
   kept, 2 sessions before first notice. No time cap.

The benchmark is identical except that it uses the single AR(1) MLE estimate instead of the 500 draws (enter when
|X - mu| >= 1.0 x band).

**The $ book.** $1M, compounding. Each trade targets 5% of the maximum book: W x 10 x equity of gross notional
(all four contracts counted). Fills are capped by the room left under **10x gross leverage** (net of the entry cost)
and by 10% of the thinnest leg's 20-session median volume, and rounded to whole flies (n, -2n, n). Margin is
exchange-style: maintenance per lot = the 99% quantile of the fly's two-session move over the past 250 moves,
initial = 1.1 x maintenance; a call cuts every position pro rata back to initial margin, at a cost.
The 10x is a cap, not a target: there are rarely enough open signals to fill it, so the average gross leverage is
about 5x.

**Data discipline.**
- Decisions at close t trade at close t+1. `tests/test_engine_lookahead.py` changes all data after a date and checks
  that every decision up to that date is unchanged, for both the MCMC and the MLE book.
- The rule was fixed on 2000-10, then frozen with written pass criteria before 2011-17 and 2018-20 were run
  (`report/freeze/`). Three settings were inherited from earlier work on 2011-17 (the 0.5-tick allowance, keep 80%,
  no time cap), so **2011-17 is a validation period, not a clean test. 2018-20 is the test.**
- 2018-20 is locked in the code (`flies.run_oos: false`, plus the environment variable `OOS_CONFIRM=yes`).
  It was opened only for the registered runs listed in `report/freeze/config_frozen.yaml` (the primary run, a
  secondary run on the 2000-10 list, and the post-hoc margin run below), and once more to check that this code
  reproduces them trade for trade. No setting was changed on the strength of a 2018-20 result except the margin rule,
  disclosed below.
- Every configuration tried on real data is counted (166) and used to deflate the expected Sharpe
  (`report/freeze/expectations.md`).

**Results.** 2000-10 and 2011-17 are from `scripts/04_extend.py C` (`results/extension/tables/C_books.csv`,
`C_mcmc_minus_mle.csv`, `figures/C_equity.png`). 2018-20 is from the frozen runs.

| | trades | Sharpe | return / yr | max DD | avg gross | HAC t | bp / trade | win |
|---|---|---|---|---|---|---|---|---|
| **2000-10** (selection period, in sample) | | | | | | | | |
| MCMC | 805 | 2.24 | 5.5% | 2.2% | 4.7x | 8.12 | 18.9 | 86% |
| MLE | 917 | 2.04 | 5.0% | 2.7% | 5.6x | 7.67 | 16.0 | 85% |
| **2011-17** (validation) | | | | | | | | |
| MCMC | 388 | 1.74 | 4.1% | 2.2% | 5.6x | 5.24 | 16.6 | 85% |
| MLE | 472 | 1.85 | 4.4% | 2.2% | 6.3x | 5.62 | 15.0 | 84% |
| **2018-20** (test) | | | | | | | | |
| MCMC | 97 | 0.97 | 2.3% | 2.4% | 4.6x | 2.05 | 14.6 | 77% |
| MLE | 148 | 0.86 | 2.4% | 2.5% | 6.8x | 1.94 | 11.4 | 77% |

Sharpe = mean / standard deviation of daily book returns x sqrt(252), with no risk-free rate subtracted: futures
need no capital beyond margin, which earns interest anyway, so the P&L is already an excess return. Annual
volatility is about 2.4% in every period, so the max drawdown happens to be close to one year's volatility.

MCMC - MLE Sharpe, with its 90% paired block-bootstrap interval: 2000-10 +0.20 [+0.02, +0.37];
2011-17 -0.11 [-0.40, +0.15]; 2018-20 +0.12 [-0.45, +0.66]. No margin call in any of these runs. Peak margin used is
6.7% of equity (2000-10), 4.0% (2011-17) and 3.0% (2018-20).

On 2011-17 both books pass the three pre-registered criteria with room to spare: HAC t 5.24 (MCMC) and 5.62 (MLE);
at +1 tick per contract per side, Sharpe 1.10 and 1.17 (10.8 and 9.6 bp per trade).

**Reproducing 2018-20.** The test period is locked. To rerun the registered test, set `flies.run_oos: true`,
`select.end: "2017-12-31"` and `select.file: data/processed/flies_selected_2017.csv`, then run
`python -m project.futures.select` and `OOS_CONFIRM=yes python -m project.futures.engine --period oos --method both`.
That gives the 2018-20 rows above, trade for trade (checked 2026-12-13).

**What the 2018-20 test shows, against the pre-registered criteria** (`report/freeze/expectations.md`; primary = MCMC):

| criterion | MCMC | MLE |
|---|---|---|
| 1. Sharpe above the -2 SE bound (-1.33) | pass (0.97) | pass (0.86) |
| 2. daily HAC t > 2 | pass, barely (2.05) | fail (1.94) |
| 3. Sharpe > 0 at +1 tick per contract per side | pass (0.51) | pass (0.33) |
| 4. no margin call under the registered margin rule (10% of gross notional) | **fail: 3 calls** | **fail: 8 calls** |
| 4b. no margin call under exchange-style margin (added after criterion 4 failed, post hoc) | pass (0) | pass (0) |

- **Criterion 4 failed because the rule was badly specified, not because of large losses.** With a 10% margin on gross
  notional at a 10x cap, a full book has zero buffer, and the fill did not reserve its entry cost. So any small loss
  at full size was a call. The cuts were 0.1-1.5% of the book; that run's Sharpe was 0.96 (MCMC) and 0.92 (MLE).
- After the failure, the fill was changed to reserve its entry cost (in every run) and exchange-style margin was
  added. Both changes, and the reason, are recorded as a dated addendum in `report/freeze/config_frozen.yaml`.
  The table above uses the revised rule.
- **The strategy earns out of sample, but less than on 2011-17, and it is concentrated:** lean hogs (HE) give about
  70% of the MCMC book's 2018-20 P&L. Three years of a Sharpe-1 strategy is too short to separate it from noise with
  confidence (± 2 SE is about ± 1.2 Sharpe).
- **MCMC vs MLE: no significant difference in any period.** The posterior wins in 2000-10 and 2018-20 and loses in
  2011-17, and each interval covers zero except 2000-10's. What the posterior does reliably is abstain. It takes 12-34%
  fewer trades, and the trades only the MLE takes earn less than the trades both books take (2000-10: 8.9 vs 17.6 bp
  per trade; 2011-17: 12.2 vs 16.0 bp; `C_who_traded.csv`).
- The registered MCMC-vs-MLE equivalence test (TOST at ±3 bp per trade) and the timing analysis are not computed yet.
- The details, including every deviation, are in `report/research_log/DECISIONS.md`.

## Pipeline

| Stage | Script | What it does | Output |
|---|---|---|---|
| data | `scripts/01_get_data.py`, `02_build_dataset.py` | raw futures tables (local copy or WRDS) and the crack spreads used by part B | `data/` |
| 1 | `scripts/03_replicate.py` | reproduces Bertram (2010) on simulated OU paths: cycle time, convergence, optimal band, variance, Sharpe band | `results/replication/` |
| 2 | `scripts/04_extend.py` | A: simulated OU, MCMC vs MLE vs z = 2. B: crack spreads 2010-17. C: futures butterflies, fly selection and the $1M MCMC and MLE books on 2000-10 and 2011-17 | `results/extension/` |

## Where things are

| Path | What |
|---|---|
| `configs/config.yaml` | every parameter and the seed; section `flies:` holds the butterfly book (periods, rule, sizing, costs, margin) |
| `src/project/models.py` | Bertram's formulas (m*, cycle time), OU simulation, MLE |
| `src/project/replication.py` | the replication checks behind tables T1-T6 |
| `src/project/extension.py` | parts A and B: policies, simulated OU, crack spreads |
| `src/project/futures/` | part C: `universe.py` (markets, flies, liquidity gate, data loading), `select.py` (AR(1) filter -> `data/processed/flies_selected.csv`), `mcmc.py` (posterior sampler), `engine.py` (daily $ book, margin), `study.py` (the part C runs) |
| `src/project/evaluation.py` | backtest for parts A-B; Sharpe, HAC t, paired bootstrap, risk report |
| `src/project/` (other files) | data, features, plotting, paths |
| `scripts/` | thin entry points, run in order |
| `tests/` | formula checks, MCMC recovery, margin, and look-ahead guards for both engines |
| `report/replication_walkthrough.md` | the stage 1 write-up |
| `report/research_log/proposal.pdf` | the submitted proposal |
| `report/research_log/DECISIONS.md` | dated log of every pre-registration, deviation and result |
| `report/freeze/` | the frozen specification for 2011-17 and 2018-20, written before those runs |
