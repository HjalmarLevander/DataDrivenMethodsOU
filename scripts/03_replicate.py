"""Stage 3: reproduce Bertram (2010) on simulated OU paths with known parameters.

Input:  configs/config.yaml (no market data).
Output: results/replication/tables/T1-T4*.csv and results/replication/figures/F0-F6*.png.

Each step checks one claim of the paper by putting the formula next to a simulation (or next to an
independent solution). Step numbers match report/replication_walkthrough.md.
"""
import numpy as np
import pandas as pd

from project import models as M
from project import paths
from project import plotting as P
from project.models import trade_times

cfg = paths.config()
R = cfg["replication"]
S, DT, N, SEED = R["s"], R["dt"], R["n_cycles"], cfg["seed"]
K20 = np.log(2) / 20                  # half-life 20 sessions, used for single examples


def save_table(name, table):
    table.round(5).to_csv(paths.REPL_T / f"{name}.csv", index=False)
    print(f"\n{name}\n{table.round(4).to_string(index=False)}")


def step1_cycle_time():
    """Claim: E[T] = (2 pi / kappa) erfi(m / (sqrt2 s)). Compare with the mean of simulated cycles."""
    rows = []
    for kappa in R["kappas"]:
        for j, m in enumerate(R["m_grid"]):
            T = M.cycle_times(kappa, S, m * S, DT, N, SEED + j)
            theory = M.expected_cycle_time(m * S, kappa, S)
            rows.append(dict(half_life=np.log(2) / kappa, m_over_s=m, theory=theory, simulated=T.mean(),
                             se=T.std() / np.sqrt(N), rel_err=T.mean() / theory - 1))
    return pd.DataFrame(rows)


def step2_convergence():
    """The small gap in step 1 comes from checking the barrier at discrete times; it must vanish as dt shrinks."""
    theory = M.expected_cycle_time(0.25 * S, K20, S)
    rows = []
    for dt in (0.04, 0.01, 0.0025, 0.000625):
        T = M.cycle_times(K20, S, 0.25 * S, dt, N, 3)
        rows.append(dict(dt=dt, rel_err=T.mean() / theory - 1, se=T.std() / np.sqrt(N) / theory))
    return pd.DataFrame(rows)


def step3_optimal_band():
    """Claim: m* maximises (2m - c) / E[T]. Solve three independent ways: first-order condition, table, brute force."""
    grid = np.linspace(1e-4, 8 * S, 400_001)
    rows = []
    for c in [c for c in R["costs"] if c > 0]:
        brute = grid[np.argmax(np.where(2 * grid > c, M.rate(grid, 0.03, S, c), -np.inf))]
        rows.append(dict(c_over_s=c, foc_root=M.m_star_foc(S, c), table=float(M.m_star(S, c)), brute_force=brute))
    return pd.DataFrame(rows)


def step4_variance():
    """Bertram's variance of the trade length: as printed, and with Psi -> Psi - Psi(1), against simulated trades.
    Bars are levels in units of s (mbar = m sqrt(2 alpha) / eta); his time unit is 1 / alpha."""
    rows = []
    for kappa in R["kappas"]:
        for j, m in enumerate(R["m_grid"]):
            T = M.cycle_times(kappa, S, m * S, 0.0025, N, SEED + 50 + j)
            rows.append(dict(half_life=np.log(2) / kappa, m_over_s=m,
                             sd_bertram_printed=np.sqrt(M.bertram_variance(-m, m, corrected=False)) / kappa,
                             sd_bertram_corrected=np.sqrt(M.bertram_variance(-m, m)) / kappa,
                             sd_simulated=T.std(), se=T.std() / np.sqrt(2 * N)))
    return pd.DataFrame(rows)


def step5_sharpe_band(c=0.1 * S):
    """The band that maximises the Sharpe ratio, for several risk-free rates, next to the return-maximising band."""
    rows = []
    for rf in (0.0, 0.0005, 0.001, 0.002):
        m = M.m_star_sharpe(K20, S, c, rf)
        rows.append(dict(rf_per_session=rf, m_star_sharpe=m, m_star_return=float(M.m_star(S, c)),
                         sharpe_at_optimum=M.sharpe(m, K20, S, c, rf)))
    return pd.DataFrame(rows)


def step6_returns(alpha=np.log(2) / 20, eta=np.sqrt(2 * np.log(2) / 20), c=0.1, n=20_000, dt=0.001):
    """E[Return] and V[Return] per unit time against simulation. Simulated trades are strung together; over blocks of
    length L the return is r times the number of completed trades, so mean / L -> E[Return] and variance / L -> V[Return]."""
    rows = []
    for j, (a, m) in enumerate(((-0.5, 0.5), (-1.0, 1.0), (-1.0, 0.5), (-0.25, 1.0))):
        T = trade_times(alpha, eta, a, m, dt, n, SEED + 200 + j)
        L = 40 * T.mean()
        n_done = np.bincount((np.cumsum(T) // L).astype(int))[:-1]       # completed trades per block (last block partial)
        R = (m - a - c) * n_done
        rows.append(dict(a=a, m=m, E_return_formula=M.return_mean(a, m, c, alpha, eta), E_return_simulated=R.mean() / L,
                         V_return_formula=M.return_var(a, m, c, alpha, eta), V_return_simulated=R.var() / L, blocks=len(R)))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------ figures
def figure_building_the_ou(rng):
    """F0: paths at three half-lives; one daily step is a straight line (AR(1)); long-run distribution N(0, s^2)."""
    fig, ax = P.axes(3)
    for hl in (5, 20, 60):
        ax[0].plot(M.simulate_ou(500, np.log(2) / hl, S, rng), lw=0.8, label=f"half-life {hl}")
    for v in (S, -S):
        ax[0].axhline(v, ls=":", c="k", lw=0.7)
    ax[0].set(xlabel="session", ylabel="X (units of s)", title="F0a: OU paths (dotted: +- s)")
    x = M.simulate_ou(20_000, K20, S, rng)
    phi = np.exp(-K20)
    ax[1].plot(x[:-1:10], x[1::10], ".", ms=2, alpha=0.4)
    ax[1].plot([-3, 3], [-3 * phi, 3 * phi], c="r", label=f"X[t+1] = {phi:.3f} X[t] (exact step)")
    ax[1].set(xlabel="X[t]", ylabel="X[t+1]", title="F0b: one daily step is an AR(1)")
    grid = np.linspace(-4, 4, 200)
    ax[2].hist(x, bins=60, density=True, alpha=0.6, label="simulated")
    ax[2].plot(grid, np.exp(-grid ** 2 / 2) / np.sqrt(2 * np.pi), c="r", label="N(0, s^2)")
    ax[2].set(xlabel="X", title="F0c: stationary distribution")
    for a in ax:
        a.legend(fontsize=8)
    P.save(fig, paths.REPL_F / "F0_building_the_ou.png")


def figure_parameter_grid(rng, T=750, dt=1e-2):
    """F7: OU paths in Bertram's notation, built as in the report: one Brownian path W, then Euler steps of
    dX = -alpha X dt + eta dW for a grid of alpha (colours) and eta (panels). Same W everywhere, so only the parameters differ."""
    W = M.brownian(T, dt=dt, rng=rng)
    t = np.arange(len(W)) * dt
    fig, ax = P.axes(3, w=4.2, h=3.2)
    for j, eta in enumerate((0.05, 0.1, 0.2)):
        for alpha in (0.01, 0.035, 0.14):
            ax[j].plot(t, M.ou_from_brownian(W, alpha, eta, dt=dt), lw=0.8,
                       label=f"alpha = {alpha} (half-life {np.log(2) / alpha:.0f})")
        ax[j].set(title=f"eta = {eta}", xlabel="time (sessions)", ylim=(-2.2, 2.2))
    ax[0].set_ylabel("X (log price)")
    ax[0].legend(fontsize=7)
    P.save(fig, paths.REPL_F / "F7_ou_alpha_nu_grid.png")


def figure_bertram_fig1(alpha=180.9670, eta=0.1538, n=41):
    """Bertram's Figure 1: E[T] and V[T] over entry a and exit m in [-0.02, 0.02] (zero where a >= m), his parameters.
    Levels are rescaled as bar = level * sqrt(2 alpha) / eta and time by 1 / alpha."""
    from scipy.special import erfi
    grid = np.linspace(-0.02, 0.02, n)
    m, a = np.meshgrid(grid, grid, indexing="ij")
    scale = np.sqrt(2 * alpha) / eta
    E = np.where(a < m, np.pi * (erfi(m * scale / np.sqrt(2)) - erfi(a * scale / np.sqrt(2))) / alpha, 0.0)
    V = np.zeros_like(E)
    for i in range(n):
        for j in range(n):
            if a[i, j] < m[i, j]:
                V[i, j] = M.bertram_variance(a[i, j] * scale, m[i, j] * scale) / alpha ** 2
    fig = P.plt.figure(figsize=(8, 8))
    for k, (Z, name) in enumerate(((E, "E[Trade Length]"), (V, "V[Trade Length]"))):
        ax = fig.add_subplot(2, 1, k + 1, projection="3d")
        ax.plot_surface(a, m, Z, cmap="Greys", edgecolor="k", linewidth=0.2)    # axes laid out as in Bertram's figure
        ax.set(xlabel="a", ylabel="m", zlabel=name[0] + "[T]", title=name)
        ax.view_init(elev=22, azim=-135)
    fig.suptitle(f"F8: Bertram's Fig. 1 reproduced (alpha = {alpha}, eta = {eta}, c = 0.001)")
    P.save(fig, paths.REPL_F / "F8_bertram_fig1.png")
    return E.max(), V.max()


def figure_returns(alpha=np.log(2) / 20, eta=np.sqrt(2 * np.log(2) / 20), c=0.1, n=8_000, dt=0.001):
    """F9: E[Return] and V[Return] per unit time against the band m (a = -m): Bertram's formulas (lines) and
    simulated trades (dots, +- 2 standard errors), computed as in step 6."""
    grid = np.linspace(0.1, 1.6, 120)
    pts = []
    for j, m in enumerate((0.25, 0.5, 0.75, 1.0, 1.25, 1.5)):
        T = trade_times(alpha, eta, -m, m, dt, n, SEED + 300 + j)
        L = 40 * T.mean()
        R = (2 * m - c) * np.bincount((np.cumsum(T) // L).astype(int))[:-1]
        k = len(R)
        pts.append((m, R.mean() / L, 2 * R.std() / L / np.sqrt(k), R.var() / L, 2 * R.var() / L * np.sqrt(2 / k)))
    pts = np.array(pts)
    fig, ax = P.axes(2)
    ax[0].plot(grid, [M.return_mean(-m, m, c, alpha, eta) for m in grid], label="Bertram's formula")
    ax[0].errorbar(pts[:, 0], pts[:, 1], pts[:, 2], fmt="o", ms=4, label="simulated")
    ax[0].set(xlabel="band m (a = -m), units of s", ylabel="E[Return] per session", title="F9a: expected return")
    ax[1].plot(grid, [M.return_var(-m, m, c, alpha, eta) for m in grid], label="Bertram's formula")
    ax[1].errorbar(pts[:, 0], pts[:, 3], pts[:, 4], fmt="o", ms=4, label="simulated")
    ax[1].set(xlabel="band m (a = -m), units of s", ylabel="V[Return] per session", title="F9b: variance of return")
    for a in ax:
        a.legend(fontsize=8)
    fig.suptitle(f"half-life 20 sessions, s = 1, c = {c}", fontsize=9)
    P.save(fig, paths.REPL_F / "F9_return_mean_variance.png")


def figure_bertram(T1):
    """F1 cycle time vs band; F2 return rate vs band (theory curves, simulated dots); F3 m* vs cost for two half-lives."""
    fig, ax = P.axes(3)
    m = np.linspace(0.05, 2.0, 200)
    for kappa in R["kappas"]:
        hl = np.log(2) / kappa
        ax[0].plot(m, M.expected_cycle_time(m * S, kappa, S), label=f"theory, half-life {hl:.0f}")
        t = T1[np.isclose(T1.half_life, hl)]
        ax[0].errorbar(t.m_over_s, t.simulated, 2 * t.se, fmt="o", ms=4)
    ax[0].set(xlabel="m / s", ylabel="E[cycle time] (sessions)", yscale="log", title="F1: cycle time")
    kappa = R["kappas"][0]
    for c in (0.02, 0.1, 0.5):
        ax[1].plot(m, M.rate(m * S, kappa, S, c), label=f"c = {c} s")
        sim = [(2 * b - c) / M.cycle_times(kappa, S, b * S, DT, 1500, 7).mean() for b in R["m_grid"]]
        ax[1].plot(R["m_grid"], sim, "o", ms=4)
        ax[1].axvline(float(M.m_star(S, c)), ls=":", lw=0.8)
    ax[1].set(xlabel="m / s", ylabel="net return per session", title="F2: return rate (dots: simulated)")
    costs = np.exp(np.linspace(np.log(1e-3), np.log(3), 100))
    for kappa, style in zip(R["kappas"], ("-", "--")):
        ax[2].plot(costs, [M.m_star_foc(S, c) for c in costs], style, label=f"half-life {np.log(2) / kappa:.0f}")
    ax[2].set(xscale="log", xlabel="c / s", ylabel="m* / s", title="F3: optimal band vs cost")
    for a in ax:
        a.legend(fontsize=8)
    P.save(fig, paths.REPL_F / "F1_F3_bertram.png")


def figure_sharpe(c=0.1 * S):
    """F4: Sharpe ratio against the band for three risk-free rates."""
    fig, ax = P.axes(1)
    m = np.linspace(0.06, 2.5, 120)
    for rf in (0.0, 0.001, 0.002):
        ax.plot(m, [M.sharpe(b * S, K20, S, c, rf) for b in m], label=f"rf = {rf} per session")
    ax.axvline(float(M.m_star(S, c)), ls=":", color="k", lw=0.8, label="return-maximising m*")
    ax.set(xlabel="m / s", ylabel="Sharpe per unit time", title=f"F4: Sharpe vs band (c = {c} s, half-life 20)")
    ax.legend(fontsize=8)
    P.save(fig, paths.REPL_F / "F4_sharpe.png")


def figure_strategy(rng, c=0.1 * S):
    """F5: Bertram's rule on one simulated path (buy at -m*, sell at +m*) and its P&L against the theoretical rate."""
    m0 = float(M.m_star(S, c))
    x = M.simulate_ou(1500, K20, S, rng)
    pos, pnl, buys, sells = 0, np.zeros(len(x)), [], []
    for t in range(1, len(x)):
        pnl[t] = pos * (x[t] - x[t - 1])
        if pos <= 0 and x[t] <= -m0:
            pnl[t] -= c / 2 if pos == 0 else c
            pos = 1
            buys.append(t)
        elif pos >= 0 and x[t] >= m0:
            pnl[t] -= c / 2 if pos == 0 else c
            pos = -1
            sells.append(t)
    fig, ax = P.axes(2, w=7)
    ax[0].plot(x, lw=0.7, c="grey")
    ax[0].plot(buys, x[buys], "^", c="g", ms=5, label="buy at -m*")
    ax[0].plot(sells, x[sells], "v", c="r", ms=5, label="sell at +m*")
    for v in (m0, -m0):
        ax[0].axhline(v, ls="--", lw=0.8)
    ax[0].set(xlabel="session", ylabel="X", title=f"F5a: Bertram's rule, half-life 20, c = 0.1 s, m* = {m0:.2f} s")
    ax[1].plot(np.cumsum(pnl), label="simulated cumulative P&L")
    ax[1].plot(np.arange(len(x)) * 2 * float(M.rate(m0, K20, S, c)), ls="--", label="theory: 2 x rate x time (long and short legs)")
    ax[1].set(xlabel="session", ylabel="P&L (units of s)", title="F5b: realised vs theoretical return")
    for a in ax:
        a.legend(fontsize=8)
    P.save(fig, paths.REPL_F / "F5_strategy_on_a_path.png")


def figure_theory_vs_simulation(T1, T1b):
    """F6: one cell's cycle-time distribution; every cell on the 45-degree line; the error vanishing with the step."""
    fig, ax = P.axes(3)
    T = M.cycle_times(K20, S, 0.5 * S, 0.0025, N, SEED)
    ET = M.expected_cycle_time(0.5 * S, K20, S)
    ax[0].hist(T, bins=60, density=True, alpha=0.6, label="simulated cycles")
    ax[0].axvline(T.mean(), c="b", label=f"simulated mean {T.mean():.1f}")
    ax[0].axvline(ET, c="r", ls="--", label=f"Bertram E[T] {ET:.1f}")
    ax[0].set(xlabel="cycle time (sessions)", title="F6a: one cell, m = 0.5 s, half-life 20")
    ax[1].plot(T1.theory, T1.simulated, "o")
    lim = [T1.theory.min() * 0.8, T1.theory.max() * 1.2]
    ax[1].plot(lim, lim, "k--", lw=0.8, label="45-degree line")
    ax[1].set(xscale="log", yscale="log", xlabel="Bertram E[T]", ylabel="simulated mean", title="F6b: every cell, theory vs simulation")
    ax[2].errorbar(T1b.dt, 100 * T1b.rel_err, 200 * T1b.se, fmt="o-")
    ax[2].axhline(0, c="k", lw=0.8)
    ax[2].set(xscale="log", xlabel="simulation step dt", ylabel="error (%), +- 2 se", title="F6c: error vanishes as dt shrinks")
    for a in ax[:2]:
        a.legend(fontsize=8)
    P.save(fig, paths.REPL_F / "F6_theory_vs_simulation.png")


if __name__ == "__main__":
    paths.ensure()
    rng = np.random.default_rng(SEED)
    print("Step 1: expected cycle time, formula vs simulation")
    T1 = step1_cycle_time()
    save_table("T1_cycle_time", T1)
    print("Step 2: the remaining gap vanishes as the simulation step shrinks")
    T1b = step2_convergence()
    save_table("T1b_cycle_time_convergence", T1b)
    print("Step 3: optimal band m* vs cost, three independent solutions")
    save_table("T2_m_star_vs_cost", step3_optimal_band())
    print("Step 4: variance of the cycle time")
    save_table("T3_cycle_time_variance", step4_variance())
    print("Step 5: Sharpe-maximising band")
    save_table("T4_m_star_sharpe", step5_sharpe_band())
    print("Step 6: expected return and variance of return per unit time")
    save_table("T5_return_mean_variance", step6_returns())
    print("Figures F0-F6")
    figure_building_the_ou(rng)
    figure_parameter_grid(rng)
    figure_returns()
    print('F8 corner values (E[T], V[T]):', [round(v, 3) for v in figure_bertram_fig1()])
    figure_bertram(T1)
    figure_sharpe()
    figure_strategy(rng)
    figure_theory_vs_simulation(T1, T1b)
    print(f"done: tables in {paths.REPL_T}, figures in {paths.REPL_F}")
