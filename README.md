# Bertram (2010) replication and an MCMC extension for crack-spread trading

**Paper:** W. K. Bertram (2010), *Analytic solutions for optimal statistical arbitrage trading*, Physica A 389(11), 2234-2243.
**Team:** Jay Patel (jnp2168), Hjalmar Levander (hdl2117). IEOR 4576, Data-Driven Methods in Finance.

Bertram's paper is analytic: it derives the expected trade-cycle time of an Ornstein-Uhlenbeck spread traded between symmetric
bands -m and +m, and the band m* that maximises the expected return per unit time net of a fixed cost. It reports no empirical
results. We therefore reproduce its stated results by (1) evaluating its formulas, (2) solving for m* three independent ways, and
(3) checking the formulas against simulated OU first-passage times.

## Reproduce

    pip install -e ".[dev]"
    make all          # 01_get_data -> 02_build_dataset -> 03_replicate -> 04_extend   (or: make replicate, make test)

All parameters and the seed are in `configs/config.yaml`. `01_get_data` copies the WRDS Datastream contract tables from a local
cache if `data.local_cache` exists, otherwise pulls them from WRDS (needs a WRDS login). The replication (`make replicate`)
needs no data.

## Results map

| Paper result | Our output | What it shows |
|---|---|---|
| Expected cycle time `E[T] = (2 pi / kappa) erfi(m / (sqrt(2) s))` | `results/replication/tables/T1_cycle_time.csv`, figure F1 | formula vs 4000 simulated cycles per cell, half-lives 20 and 60 |
| (simulation accuracy) | `T1b_cycle_time_convergence.csv` | the small excess of simulated over theoretical time is discrete monitoring of the barrier: it vanishes as the step shrinks (+11% at dt 0.04 -> -1.4% +- 1.6% at dt 0.0006) |
| Optimal band m* maximising (2m - c) / E[T] | `T2_m_star_vs_cost.csv`, figure F2 | first-order-condition root, lookup table and brute-force argmax agree to 1e-4 |
| m* depends on (kappa, sigma) only through s = sigma / sqrt(2 kappa) | figure F3, `tests/test_bertram.py` | identical m*(c) curves for half-lives 20 and 60 |
| Variance of the cycle time and the Sharpe-maximising band | `T3_cycle_time_variance.csv`, `T4_m_star_sharpe.csv`, figure F4 | variance by Siegert's first-passage recursion (its mean reproduces Bertram's erfi formula to 0.3%; its sd matches simulated cycles); Sharpe-optimal bands per risk-free rate |
| (all of the above, with figures and full tables) | `report/replication_walkthrough.md` | visual walkthrough: data process, how the OU is built, theory vs simulation side by side |
| Extension: MCMC posterior thresholds vs MLE and z = 2 | `results/extension/tables/A_simulated.csv`, `B_crack_dev.csv`, figure A | preliminary; see `report/phase1.md` |

## Layout

`src/project/` holds all logic (`models.py` Bertram formulas, simulation, MLE, posterior; `data.py` fixed-contract spreads; `features.py`
signals; `evaluation.py` backtest and metrics); `scripts/` are thin entry points run in order; `results/` is generated and can be deleted.
Research code and history: `src/ouspread/` (the research package used by `notebooks/`), `notebooks/hjalmar/` (exploratory scripts; never the source of a reported result), and `report/research_log/` (proposal versions and `DECISIONS.md`, the append-only log of every pre-registration, deviation and result). `tests/test_no_lookahead.py` guards against look-ahead.
