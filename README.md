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
up to 2017-12-31 is read.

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

**Selection.** Before trading, each fly is tested for mean reversion on its 2000-10 data only: a pooled AR(1)
(Dickey-Fuller) regression, with the p-value from the fly's own simulated random walks. Flies with p < 0.001 are
traded.

**The daily rule** (`src/project/futures/engine.py`). At each close:

1. update the posterior of (kappa, mu, sigma) with the proposal's Metropolis-Hastings sampler: 500 chains kept through
   the contract year, the proposal's priors, and earlier contract years counted as 250 sessions of data;
2. for each of the 500 posterior draws, compute Bertram's band;
3. if at least 70% of the draws put X_t beyond the band, sell (or buy) one fly at the next close;
4. exit at the opposite band, after 63 sessions, or just before expiry. Cost: 2.5 bp of each leg's notional per side.

The benchmark is identical except that it uses the single MLE (AR(1)) estimate instead of the 500 draws.

**Data discipline.** Only data up to 2017 is used; 2018 onward is held back as a test that has not been run. The
selection uses 2000-10, so 2011-17 is out of sample for it. Decisions at close t trade at close t+1, and an audit that
corrupts all later data leaves every earlier decision unchanged (600 of 600 checks, run on the research version of
this engine, which `src/project/futures/` reproduces trade for trade).

**Result** (`results/stage2/summary.csv`, `equity.png`). 100 of 189 flies pass the filter (energy 38, grains 28,
softs 15, metals 10, livestock 8, dairy 1). $1M, sized to 10% volatility on 2000-10, no compounding:

| | Sharpe 2000-10 | Sharpe 2011-17 | profit per year 2000-10 / 2011-17 | max drawdown 2000-10 / 2011-17 |
|---|---|---|---|---|
| MCMC posterior | 0.80 | **1.14** | $80k / $94k | 21% / 13% |
| MLE plug-in | **0.95** | 1.04 | $95k / $105k | 12% / 11% |

The selection carries out of sample: flies that rejected a random walk in 2000-10 earn in 2011-17, and the flies it
rejects earn about nothing. On the selected flies the two estimators are close. The posterior's advantage is
abstention: it takes about half as many trades, and on flies whose OU fit is weak it stays out where the plug-in keeps
trading and loses (across all 404 flies and spreads without the filter: MCMC Sharpe 0.78 / 0.54, MLE 0.16 / 0.48, worst
drawdown 18% vs 48%). The details are in `report/research_log/DECISIONS.md`.

### In progress (Dec 2026): entry rule and exit. Not yet in the committed code

These changes have been tested but are not yet in `engine.py`. The table above still uses the original rule.

- **Entry, "keep 80%" (the professor's rule).** A signal at close t no longer fills unconditionally at close t+1.
  We compute the net edge e = s (mu_t - X) - cost, with the centre and band frozen at t. On day t+1, about
  5 minutes before the close (we use the settlement price as a stand-in), we trade only if e_{t+1} > 0 and
  e_{t+1} >= 0.8 e_t. Otherwise we skip the trade. This filters out flies that revert overnight before we can get in.
  Thresholds from 60% to 100% give about the same result.
- **Exit at theta, not at the opposite band.** We close when X gets back to the centre mu, not at -m. Few trades ever
  reach -m (about 44%), and the theta exit tested better.
- **Results** (Sharpe, one lot per fly, the 2000-10 selected flies; no 2018+ data used):

  | rule | train 2000-10 | test 2011-17 |
  |---|---|---|
  | MCMC 60%, fill t+1 regardless | 1.13 | 1.45 |
  | MCMC 60%, keep 60% (best setting on train) | 2.33 | **1.63** |
  | MLE, keep 80% | 2.05 | 1.90 |

  Train numbers use flies selected on that same period, so quote the test column. The gain from the keep rule is worth
  about one tick per contract. With 1 extra tick of slippage per contract on both entry and exit, MCMC keep 60% falls
  to about 0.8 on test (MLE keep 80%: about 0.6). The case for MCMC: it holds up better than MLE as costs rise.
  Diversification drives much of the Sharpe. A single fly has a median test Sharpe of about 0.2, and P&L across
  flies is roughly uncorrelated.
- **Not settled yet:** whether the price 5 minutes before the close really matches settlement (needs intraday data),
  and opening 2018+ once, on a frozen spec.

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
