# Bertram (2010) replication and an MCMC extension for crack-spread trading

**Paper:** W. K. Bertram (2010), *Analytic solutions for optimal statistical arbitrage trading*, Physica A 389(11), 2234-2243.
Equation, table and figure numbers in this repository follow the 2009 version of the paper (SSRN 1505073).
**Team:** Jay Patel (jnp2168), Hjalmar Levander (hdl2117). IEOR 4576, Data-Driven Methods in Finance.

Bertram's paper is analytic: it derives the expected trade-cycle time of an Ornstein-Uhlenbeck spread traded between symmetric
bands -m and +m, and the band m* that maximises the expected return per unit time net of a fixed cost. Further, it also maximizes sharpe.

It reports no empirical results that assumes that unknown non-constant varibles in OU processes are known and constant. The goal of this project is to reproduce the results of Bertram and then extend it by using MCMC to estimate key varibles like $\kappa, \sigma$.

We reproduce its stated results by (1) evaluating its formulas, (2) solving for m* three independent ways, and
(3) checking the formulas against simulated OU first-passage times.

## Setup and reproduction (for running in your own environment)

Requirements: Python 3.10 or newer. No market data or WRDS account is needed for the replication stage as parameters are supplied by Bertram's paper.

```bash
# 1. get the code (unzip the archive, or clone) and enter the folder
cd DataDrivenMethodsOU

# 2. create a fresh environment and install the package with its dependencies
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

# 3. reproduce Bertram (2010) and run the checks
python scripts/03_replicate.py       # or: make replicate   (takes about 8-10 minutes)
pytest -q tests/test_bertram.py tests/test_no_lookahead.py
```

Step 3 writes `results/replication/tables/T1-T6*.csv` and the figures `F0-F9*.png` and `B1-B5*.png` (Bertram's Figures 1-5) in `results/replication/figures/` (copies are already committed).
The output is deterministic: the seed is set in `configs/config.yaml`, which is where all parameters are located. 

**Extension (optional, preliminary).** `make all` (or scripts `01_get_data.py` -> `04_extend.py` in order) also runs the
extension. Its market-data part needs the WRDS Datastream futures tables: `01_get_data.py` reads a local copy if
`data.local_cache` in `configs/config.yaml` points to one, otherwise it pulls from WRDS (requires a WRDS login). Without
data, `04_extend.py` still runs its simulated part. 

If you run `01_get_data.py` change `wrds_user` inside `configs/config.yaml` to your own WRDS username. 

Note: the extension is still in progress and should not be seen as completed.

## Pipeline

| Stage | Script | What it does | Input | Output | Needed for the replication? |
|---|---|---|---|---|---|
| 1 | `scripts/01_get_data.py` | copies (or pulls from WRDS) the raw futures contract tables | local copy or WRDS login | `data/raw/` | no |
| 2 | `scripts/02_build_dataset.py` | builds the gasoline and distillate crack spreads, one delivery month at a time | `data/raw/` | `data/processed/` | no |
| 3 | `scripts/03_replicate.py` | reproduces Bertram (2010) on simulated OU paths, in five steps (cycle time, convergence, optimal band, variance, Sharpe band) | `configs/config.yaml` | `results/replication/` | **yes, this is the replication** |
| 4 | `scripts/04_extend.py` | extension (preliminary): estimated parameters, MCMC vs MLE vs z = 2 | config, `data/processed/` | `results/extension/` | no |

All logic lives in `src/project/`; the scripts only call it. `models.py` holds Bertram's formulas and the OU simulation.

## Results map

| Paper result | Our output | What it shows |
|---|---|---|
| Expected cycle time `E[T] = (2 pi / kappa) erfi(m / (sqrt(2) s))` | `results/replication/tables/T1_cycle_time.csv`, figure F1 | formula vs 4000 simulated cycles per cell, half-lives 20 and 60 |
| (simulation accuracy) | `T1b_cycle_time_convergence.csv` | the simulation (Wiener increments, Euler steps) converges to the formula as the step shrinks: +6.0% at dt 0.01, +0.9% at 0.001, +1.6% +- 1.7% at 0.0001 |
| Optimal band m* maximising (2m - c) / E[T] | `T2_m_star_vs_cost.csv`, figure F2 | first-order-condition root, lookup table and brute-force argmax agree to 1e-4 |
| m* depends on (kappa, sigma) only through s = sigma / sqrt(2 kappa) | figure F3, `tests/test_bertram.py` | identical m*(c) curves for half-lives 20 and 60 |
| Variance of the trade length | `T3` | Bertram's eq. (10) against simulated trades; it matches (his Psi is the digamma shifted by psi(1)). The printed equation has two typos: w2(m) for w2(m-bar), sqrt2 x for sqrt2 z. |
| **The replication report** | `report/replication_walkthrough.md` | the write-up: the model, how we simulate it, each result checked against simulation and against Bertram's tables and figures |
| Extension: MCMC posterior thresholds vs MLE and z = 2 | `results/extension/tables/A_simulated.csv`, `B_crack_dev.csv`, figure A | preliminary, for the proposal resubmission; not part of the reproduction |

## Layout

`src/project/` holds all logic (`models.py` Bertram formulas, simulation, MLE, posterior; `data.py` fixed-contract spreads; `features.py`
signals; `evaluation.py` backtest and metrics); `scripts/` are thin entry points run in order; `results/` is generated and can be deleted.
Research code and history: `src/ouspread/` (the research package used by `notebooks/`), `notebooks/hjalmar/` (exploratory scripts; never the source of a reported result), and `report/research_log/` (proposal versions and `DECISIONS.md`, the append-only log of every pre-registration, deviation and result). `tests/test_no_lookahead.py` guards against look-ahead.
