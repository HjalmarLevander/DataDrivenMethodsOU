"""Stage 3: reproduce Bertram (2010), "Analytic solutions for optimal statistical arbitrage trading".

Input:  configs/config.yaml (no market data).
Output: tables T1-T6 in results/replication/tables, figures F0-F9 and B1-B5 in results/replication/figures.
Checks (src/project/replication.py), formulas (src/project/models.py), figures (src/project/plotting.py):
  Section 2 of the paper: T1 expected trade length, T1b convergence in dt, T3 variance of the trade length (T3b: its widest band with 25x the trades),
  T6 return mean and variance per unit time (all against simulation), T2 optimal band solved three ways.
  Section 3: T4 and T5, his Tables 1 and 2, our numbers next to his printed ones.
"""
import numpy as np

from project import paths
from project import plotting as P
from project.replication import (
    SEED,
    bertram_table1,
    bertram_table2,
    check_optimal_band,
    check_returns,
    check_simulation_step,
    check_trade_length_mean,
    check_trade_length_variance,
    check_wide_band_variance,
    save_table,
    simulate_cells,
)

if __name__ == "__main__":
    paths.ensure()

    print("Section 2: trade length and return, formula vs simulation")
    sims = simulate_cells()
    T1 = check_trade_length_mean(sims)
    save_table("T1_cycle_time", T1)
    T1b = check_simulation_step()
    save_table("T1b_cycle_time_convergence", T1b)
    save_table("T3_trade_length_variance", check_trade_length_variance(sims))
    save_table("T3b_wide_band_variance", check_wide_band_variance())
    save_table("T6_return_mean_variance", check_returns())
    save_table("T2_m_star_vs_cost", check_optimal_band())

    print("Section 3: optimal strategies, Bertram's Tables 1 and 2")
    save_table("T4_bertram_table1", bertram_table1())
    save_table("T5_bertram_table2", bertram_table2())

    print("Figures")
    P.replication_figures(T1, T1b, sims, np.random.default_rng(SEED))
    print(f"done: tables in {paths.REPL_T}, figures in {paths.REPL_F}")
