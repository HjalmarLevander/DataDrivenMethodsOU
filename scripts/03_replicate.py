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
    """Bertram's variance of the trade length (eq. 10, with his Psi = psi - psi(1)) against simulated trades."""
    rows = []
    for kappa in R["kappas"]:
        for j, m in enumerate(R["m_grid"]):
            T = M.cycle_times(kappa, S, m * S, 0.0025, N, SEED + 50 + j)
            rows.append(dict(half_life=np.log(2) / kappa, m_over_s=m, sd_formula=np.sqrt(M.bertram_variance(-m, m)) / kappa,
                             sd_simulated=T.std(), se=T.std() / np.sqrt(2 * N)))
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


def step5_bertram_table1():
    """Bertram's Table 1: optimal entry a (eq. 13), its approximation (eq. 14) and the maximum expected return, per cost c."""
    rows = []
    for c, a_p, ap_p, mu_p, mup_p in PAPER_T1:
        a, ap = M.optimal_entry(c, ALPHA, ETA), M.optimal_entry_approx(c, ALPHA, ETA)
        rows.append(dict(c=c, a_paper=a_p, a_ours=a, a_approx_paper=ap_p, a_approx_ours=ap,
                         mu_paper=mu_p, mu_ours=M.return_mean(a, -a, c, ALPHA, ETA),
                         mu_approx_paper=mup_p, mu_approx_ours=M.return_mean(ap, -ap, c, ALPHA, ETA)))
    return pd.DataFrame(rows)


def step6_bertram_table2(c=0.001):
    """Bertram's Table 2: the Sharpe-maximising entry a (eq. 16), S*, mu and sigma^2, per risk-free rate rf."""
    rows = []
    for rf, a_p, S_p, mu_p, v_p in PAPER_T2:
        a = M.optimal_sharpe_entry(c, rf, ALPHA, ETA)
        rows.append(dict(rf=rf, a_paper=a_p, a_ours=a, S_paper=S_p, S_ours=M.sharpe(a, -a, c, rf, ALPHA, ETA),
                         mu_paper=mu_p, mu_ours=M.return_mean(a, -a, c, ALPHA, ETA),
                         var_paper=v_p, var_ours=M.return_var(a, -a, c, ALPHA, ETA)))
    return pd.DataFrame(rows)


def step7_returns(alpha=np.log(2) / 20, eta=np.sqrt(2 * np.log(2) / 20), c=0.1, n=20_000, dt=0.001):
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


def surfaces(name, panels, n=41):
    """Surface plots over entry a and exit m in [-0.02, 0.02], laid out as in Bertram's figures (zero where there is no trade)."""
    grid = np.linspace(-0.02, 0.02, n)
    a, m = np.meshgrid(grid, grid, indexing="ij")
    fig = P.plt.figure(figsize=(8, 4 * len(panels)))
    for k, (title, f, zlabel) in enumerate(panels):
        Z = np.array([[f(a[i, j], m[i, j]) for j in range(n)] for i in range(n)])
        ax = fig.add_subplot(len(panels), 1, k + 1, projection="3d")
        ax.plot_surface(a, m, Z, cmap="Greys", edgecolor="k", linewidth=0.2)
        ax.set(xlabel="a", ylabel="m", zlabel=zlabel, title=title)
        ax.view_init(elev=22, azim=-135)
    P.save(fig, paths.REPL_F / f"{name}.png")


def figure_bertram_1_to_3(c=0.001, rf=0.01):
    """Bertram's Figures 1-3: E[T] and V[T]; E[Return] and V[Return]; the Sharpe ratio (returns only where m - a > c)."""
    on = lambda a, m: a < m
    pays = lambda a, m: m - a > c
    surfaces("B1_trade_length", [
        ("E[Trade Length]", lambda a, m: M.trade_length_mean(a, m, ALPHA, ETA) if on(a, m) else 0.0, "E[T]"),
        ("V[Trade Length]", lambda a, m: M.trade_length_var(a, m, ALPHA, ETA) if on(a, m) else 0.0, "V[T]")])
    surfaces("B2_return", [
        ("E[Return]", lambda a, m: M.return_mean(a, m, c, ALPHA, ETA) if pays(a, m) else 0.0, "mu(a,m,c)"),
        ("V[Return]", lambda a, m: M.return_var(a, m, c, ALPHA, ETA) if pays(a, m) else 0.0, "sigma^2(a,m,c)")])
    surfaces("B3_sharpe", [
        ("Sharpe Ratio", lambda a, m: max(M.sharpe(a, m, c, rf, ALPHA, ETA), 0.0) if pays(a, m) else 0.0, "S(a,m,c,r)")])


def figure_bertram_4_and_5(c=0.001):
    """Bertram's Figure 4 (optimal entry and maximum E[Return] vs cost, exact and approximate) and Figure 5 (Sharpe vs rf)."""
    cs = np.linspace(1e-5, 0.01, 200)
    a, ap = [M.optimal_entry(x, ALPHA, ETA) for x in cs], [M.optimal_entry_approx(x, ALPHA, ETA) for x in cs]
    fig, ax = P.axes(2, w=6)
    ax[0].plot(cs, a, "k", label="numerical, eq. 13")
    ax[0].plot(cs, ap, "k--", label="approximation, eq. 14")
    ax[0].set(xlabel="c", ylabel="a", title="Optimal Trade Entry vs Trans. Costs")
    ax[1].plot(cs, [M.return_mean(x, -x, y, ALPHA, ETA) for x, y in zip(a, cs)], "k", label="numerical")
    ax[1].plot(cs, [M.return_mean(x, -x, y, ALPHA, ETA) for x, y in zip(ap, cs)], "k--", label="approximation")
    ax[1].set(xlabel="c", ylabel="mu*(a,c)", title="Max E[Return] vs Trans. Costs")
    for x in ax:
        x.legend(fontsize=8)
    P.save(fig, paths.REPL_F / "B4_optimal_entry_vs_cost.png")
    rfs = np.linspace(0.0005, 0.05, 150)
    a = [M.optimal_sharpe_entry(c, r, ALPHA, ETA) for r in rfs]
    fig, ax = P.axes(2, w=6)
    ax[0].plot(rfs, a, "k")
    ax[0].set(xlabel="rf", ylabel="a", title="Optimal Trade Entry vs Risk-free Rate")
    ax[1].plot(rfs, [M.sharpe(x, -x, c, r, ALPHA, ETA) for x, r in zip(a, rfs)], "k")
    ax[1].set(xlabel="rf", ylabel="S*(a,c,r)", title="Max Sharpe Ratio vs Risk-free Rate")
    P.save(fig, paths.REPL_F / "B5_sharpe_vs_riskfree.png")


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
    print("Step 1: expected trade length, formula vs simulation")
    T1 = step1_cycle_time()
    save_table("T1_cycle_time", T1)
    print("Step 2: the remaining gap vanishes as the simulation step shrinks")
    T1b = step2_convergence()
    save_table("T1b_cycle_time_convergence", T1b)
    print("Step 3: optimal band vs cost, three independent solutions")
    save_table("T2_m_star_vs_cost", step3_optimal_band())
    print("Step 4: variance of the trade length, formula vs simulation")
    save_table("T3_trade_length_variance", step4_variance())
    print("Step 5: Bertram's Table 1 (maximum expected return)")
    save_table("T4_bertram_table1", step5_bertram_table1())
    print("Step 6: Bertram's Table 2 (maximum Sharpe ratio)")
    save_table("T5_bertram_table2", step6_bertram_table2())
    print("Step 7: expected return and variance of return, formula vs simulation")
    save_table("T6_return_mean_variance", step7_returns())
    print("Figures")
    figure_building_the_ou(rng)
    figure_parameter_grid(rng)
    figure_strategy(rng)
    figure_bertram(T1)
    figure_theory_vs_simulation(T1, T1b)
    figure_returns()
    figure_bertram_1_to_3()
    figure_bertram_4_and_5()
    print(f"done: tables in {paths.REPL_T}, figures in {paths.REPL_F}")
