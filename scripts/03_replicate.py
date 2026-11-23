"""Stage 3: reproduce Bertram (2010), "Analytic solutions for optimal statistical arbitrage trading".

Input:  configs/config.yaml (no market data).
Output: tables T1-T6 in results/replication/tables, figures F0-F9 and B1-B5 in results/replication/figures.

How each result is checked:
  Section 2 of the paper (trade length and return): the formula against simulated trades. Every simulation builds the
  OU from Wiener increments dW ~ N(0, dt) with Euler steps (dt in the config, 1e-4 sessions)
      T1  expected trade length E[T]           T1b  the simulation converges to the formula as dt shrinks
      T3  variance of the trade length V[T]    T6   expected return and variance of return per unit time
      T2  optimal band, solved three independent ways
  Section 3 of the paper (optimal strategies): our numbers next to his printed ones
      T4  his Table 1 (maximum expected return)   T5  his Table 2 (maximum Sharpe ratio)
The formulas live in src/project/models.py, the figures in src/project/plotting.py.
"""
import numpy as np
import pandas as pd

from project import models as M
from project import paths
from project import plotting as P

cfg = paths.config()
R = cfg["replication"]
S, DT, N, SEED = R["s"], R["dt"], R["n_cycles"], cfg["seed"]
K20 = np.log(2) / 20                  # half-life 20 sessions, used for single examples


def save_table(name, table):
    table.round(8).to_csv(paths.REPL_T / f"{name}.csv", index=False)
    print(f"\n{name}\n{table.round(4).to_string(index=False)}")


def simulate_cells():
    """Simulated trades -m -> +m -> -m for every half-life and band in the config (shared by T1, T3 and the figures)."""
    sims = {}
    for kappa in R["kappas"]:
        for j, m in enumerate(R["m_grid"]):
            sims[kappa, m] = M.many_trades(kappa, S * np.sqrt(2 * kappa), -m * S, m * S, DT, N, SEED + j)
    return sims


def check_trade_length_mean(sims):
    """Bertram's E[T] (eq. 9) against the mean of the simulated trades."""
    rows = []
    for (kappa, m), T in sims.items():
        theory = M.expected_cycle_time(m * S, kappa, S)
        rows.append(dict(half_life=np.log(2) / kappa, m_over_s=m, theory=theory, simulated=T.mean(),
                         se=T.std() / np.sqrt(N), rel_err=T.mean() / theory - 1))
    return pd.DataFrame(rows)


def check_simulation_step():
    """The simulated trades approach the formula as the Euler step dt shrinks (half-life 20, band 0.25 s)."""
    theory = M.expected_cycle_time(0.25 * S, K20, S)
    rows = []
    for dt in (0.01, 0.001, 0.0001):
        T = M.many_trades(K20, S * np.sqrt(2 * K20), -0.25 * S, 0.25 * S, dt, N, 3)
        rows.append(dict(dt=dt, rel_err=T.mean() / theory - 1, se=T.std() / np.sqrt(N) / theory))
    return pd.DataFrame(rows)


def check_optimal_band():
    """Claim: m* maximises (2m - c) / E[T]. Solve three independent ways: first-order condition, table, brute force."""
    grid = np.linspace(1e-4, 8 * S, 400_001)
    rows = []
    for c in [c for c in R["costs"] if c > 0]:
        brute = grid[np.argmax(np.where(2 * grid > c, M.rate(grid, 0.03, S, c), -np.inf))]
        rows.append(dict(c_over_s=c, foc_root=M.m_star_foc(S, c), table=float(M.m_star(S, c)), brute_force=brute))
    return pd.DataFrame(rows)


def bootstrap_se_of_sd(T, reps=2000, seed=0):
    """Standard error of a sample sd, with no normality assumption.

    T.std() / sqrt(2N) assumes T is Gaussian. Trade lengths are first-passage times --
    heavy-tailed (kurtosis 6-9, not 3) -- so that formula understates the true error bar by
    roughly sqrt((kurtosis - 1) / 2), about 1.5-1.6x at the widest bands here. The bootstrap
    makes no such assumption: resample T with replacement and read off the spread of the
    resulting sd directly."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(T), size=(reps, len(T)))
    return T[idx].std(axis=1).std()


def check_trade_length_variance(sims):
    """Bertram's V[T] (eq. 10, with his Psi = psi - psi(1)) against the spread of the same simulated trades."""
    rows = []
    for (kappa, m), T in sims.items():
        rows.append(dict(half_life=np.log(2) / kappa, m_over_s=m, sd_formula=np.sqrt(M.bertram_variance(-m, m)) / kappa,
                         sd_simulated=T.std(), se=bootstrap_se_of_sd(T, seed=SEED)))
    return pd.DataFrame(rows)


ALPHA, ETA = 180.9670, 0.1538            # Bertram's example (ANZ.AX / ANZ.NZ), used in his Tables 1-2 and Figures 1-5
PAPER_T1 = [(0.001, -0.0047152, -0.0048750, 0.49236, 0.492250), (0.002, -0.0060232, -0.0063549, 0.44219, 0.441760),
            (0.003, -0.0069778, -0.0074910, 0.40214, 0.401160), (0.004, -0.0077651, -0.0084682, 0.36797, 0.366200),
            (0.005, -0.0084523, -0.0093531, 0.33790, 0.335130), (0.006, -0.0090721, -0.0101780, 0.31095, 0.306960),
            (0.015, -0.0133720, -0.0165920, 0.14860, 0.127780), (0.0175, -0.0143940, -0.0182670, 0.11961, 0.094441),
            (0.020, -0.0153880, -0.0199340, 0.09536, 0.067177)]
PAPER_T2 = [(0.001, -0.0046075, 9.2824, 0.49231, 0.0021698), (0.002, -0.0058600, 8.1947, 0.48757, 0.0023423),
            (0.003, -0.0068033, 7.3497, 0.47782, 0.0024544), (0.004, -0.0076014, 6.6449, 0.46638, 0.0025421),
            (0.005, -0.0083134, 6.0371, 0.45405, 0.0026159), (0.006, -0.0089681, 5.5027, 0.44115, 0.0026800),
            (0.015, -0.0138010, 2.5102, 0.31271, 0.0029518), (0.0175, -0.0150020, 2.0220, 0.27554, 0.0029215),
            (0.020, -0.0161780, 1.6249, 0.23890, 0.0028357)]


def bertram_table1():
    """Bertram's Table 1: optimal entry a (eq. 13), its approximation (eq. 14) and the maximum expected return, per cost c."""
    rows = []
    for c, a_p, ap_p, mu_p, mup_p in PAPER_T1:
        a, ap = M.optimal_entry(c, ALPHA, ETA), M.optimal_entry_approx(c, ALPHA, ETA)
        rows.append(dict(c=c, a_paper=a_p, a_ours=a, a_approx_paper=ap_p, a_approx_ours=ap,
                         mu_paper=mu_p, mu_ours=M.return_mean(a, -a, c, ALPHA, ETA),
                         mu_approx_paper=mup_p, mu_approx_ours=M.return_mean(ap, -ap, c, ALPHA, ETA)))
    return pd.DataFrame(rows)


def bertram_table2(c=0.001):
    """Bertram's Table 2: the Sharpe-maximising entry a (eq. 16), S*, mu and sigma^2, per risk-free rate rf."""
    rows = []
    for rf, a_p, S_p, mu_p, v_p in PAPER_T2:
        a = M.optimal_sharpe_entry(c, rf, ALPHA, ETA)
        rows.append(dict(rf=rf, a_paper=a_p, a_ours=a, S_paper=S_p, S_ours=M.sharpe(a, -a, c, rf, ALPHA, ETA),
                         mu_paper=mu_p, mu_ours=M.return_mean(a, -a, c, ALPHA, ETA),
                         var_paper=v_p, var_ours=M.return_var(a, -a, c, ALPHA, ETA)))
    return pd.DataFrame(rows)


def check_returns(alpha=np.log(2) / 20, eta=np.sqrt(2 * np.log(2) / 20), c=0.1, n=10_000, dt=DT):
    """E[Return] and V[Return] per unit time against simulation. Simulated trades are strung together; over blocks of
    length L the return is r times the number of completed trades, so mean / L -> E[Return] and variance / L -> V[Return]."""
    rows = []
    for j, (a, m) in enumerate(((-0.5, 0.5), (-1.0, 1.0), (-1.0, 0.5), (-0.25, 1.0))):
        T = M.many_trades(alpha, eta, a, m, dt, n, SEED + 200 + j)
        L = 40 * T.mean()
        n_done = np.bincount((np.cumsum(T) // L).astype(int))[:-1]       # completed trades per block (last block partial)
        R = (m - a - c) * n_done
        rows.append(dict(a=a, m=m, E_return_formula=M.return_mean(a, m, c, alpha, eta), E_return_simulated=R.mean() / L,
                         V_return_formula=M.return_var(a, m, c, alpha, eta), V_return_simulated=R.var() / L, blocks=len(R)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    paths.ensure()

    print("Section 2: trade length and return, formula vs simulation")
    sims = simulate_cells()
    T1 = check_trade_length_mean(sims)
    save_table("T1_cycle_time", T1)
    T1b = check_simulation_step()
    save_table("T1b_cycle_time_convergence", T1b)
    save_table("T3_trade_length_variance", check_trade_length_variance(sims))
    save_table("T6_return_mean_variance", check_returns())
    save_table("T2_m_star_vs_cost", check_optimal_band())

    print("Section 3: optimal strategies, Bertram's Tables 1 and 2")
    save_table("T4_bertram_table1", bertram_table1())
    save_table("T5_bertram_table2", bertram_table2())

    print("Figures")
    P.replication_figures(T1, T1b, sims, np.random.default_rng(SEED))
    print(f"done: tables in {paths.REPL_T}, figures in {paths.REPL_F}")
