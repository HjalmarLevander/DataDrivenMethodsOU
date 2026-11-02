"""Figures for the replication (results/replication/figures). Called once from scripts/03_replicate.py."""

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import models as M  # noqa: E402
from . import paths  # noqa: E402

cfg = paths.config()
R = cfg["replication"]
S, DT, N, SEED = R["s"], R["dt"], R["n_cycles"], cfg["seed"]
K20 = np.log(2) / 20
ALPHA, ETA = 180.9670, 0.1538  # Bertram's example parameters


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def axes(n=1, w=5.5, h=4.0):
    fig, ax = plt.subplots(1, n, figsize=(w * n, h))
    return fig, ax


def replication_figures(T1, T1b, sims, rng):
    """Every replication figure: F0-F9 (our checks) and B1-B5 (local analytical figure identifiers)."""
    figure_building_the_ou(rng)
    figure_parameter_grid(rng)
    figure_strategy()
    figure_bertram(T1)
    figure_theory_vs_simulation(T1, T1b, sims)
    figure_returns()
    figure_bertram_1_to_3()
    figure_bertram_4_and_5()


def figure_building_the_ou(rng):
    """F0: paths at three half-lives; one daily step is a straight line (AR(1)); long-run distribution N(0, s^2)."""
    fig, ax = axes(3)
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
    ax[2].plot(grid, np.exp(-(grid**2) / 2) / np.sqrt(2 * np.pi), c="r", label="N(0, s^2)")
    ax[2].set(xlabel="X", title="F0c: stationary distribution")
    for a in ax:
        a.legend(fontsize=8)
    save(fig, paths.REPL_F / "F0_building_the_ou.png")


def figure_parameter_grid(rng, T=750, dt=1e-2):
    """F7: OU paths in Bertram's notation, built as in the report: one Brownian path W, then Euler steps of
    dX = -alpha X dt + eta dW for a grid of alpha (colours) and eta (panels). Same W everywhere, so only the parameters differ."""
    W = M.brownian(T, dt=dt, rng=rng)
    t = np.arange(len(W)) * dt
    fig, ax = axes(3, w=4.2, h=3.2)
    for j, eta in enumerate((0.05, 0.1, 0.2)):
        for alpha in (0.01, 0.035, 0.14):
            ax[j].plot(
                t,
                M.ou_from_brownian(W, alpha, eta, dt=dt),
                lw=0.8,
                label=f"alpha = {alpha} (half-life {np.log(2) / alpha:.0f})",
            )
        ax[j].set(title=f"eta = {eta}", xlabel="time (sessions)", ylim=(-2.2, 2.2))
    ax[0].set_ylabel("X (log price)")
    ax[0].legend(fontsize=7)
    save(fig, paths.REPL_F / "F7_ou_alpha_nu_grid.png")


def surfaces(name, panels, n=41):
    """Surface plots over entry a and exit m in [-0.02, 0.02], laid out as in Bertram's figures (zero where there is no trade)."""
    grid = np.linspace(-0.02, 0.02, n)
    a, m = np.meshgrid(grid, grid, indexing="ij")
    fig = plt.figure(figsize=(8, 4 * len(panels)))
    for k, (title, f, zlabel) in enumerate(panels):
        Z = np.array([[f(a[i, j], m[i, j]) for j in range(n)] for i in range(n)])
        ax = fig.add_subplot(len(panels), 1, k + 1, projection="3d")
        ax.plot_surface(a, m, Z, cmap="Greys", edgecolor="k", linewidth=0.2)
        ax.set(xlabel="a", ylabel="m", zlabel=zlabel, title=title)
        ax.view_init(elev=22, azim=-135)
    save(fig, paths.REPL_F / f"{name}.png")


def figure_bertram_1_to_3(c=0.001, rf=0.01):
    """Analytical surfaces B1-B3: E[T] and V[T]; E[Return] and V[Return]; the Sharpe ratio (returns only where m - a > c)."""
    on = lambda a, m: a < m
    pays = lambda a, m: m - a > c
    surfaces(
        "B1_trade_length",
        [
            (
                "E[Trade Length]",
                lambda a, m: M.trade_length_mean(a, m, ALPHA, ETA) if on(a, m) else 0.0,
                "E[T]",
            ),
            (
                "V[Trade Length]",
                lambda a, m: M.trade_length_var(a, m, ALPHA, ETA) if on(a, m) else 0.0,
                "V[T]",
            ),
        ],
    )
    surfaces(
        "B2_return",
        [
            (
                "E[Return]",
                lambda a, m: M.return_mean(a, m, c, ALPHA, ETA) if pays(a, m) else 0.0,
                "mu(a,m,c)",
            ),
            (
                "V[Return]",
                lambda a, m: M.return_var(a, m, c, ALPHA, ETA) if pays(a, m) else 0.0,
                "sigma^2(a,m,c)",
            ),
        ],
    )
    surfaces(
        "B3_sharpe",
        [
            (
                "Sharpe Ratio",
                lambda a, m: max(M.sharpe(a, m, c, rf, ALPHA, ETA), 0.0) if pays(a, m) else 0.0,
                "S(a,m,c,r)",
            )
        ],
    )


def figure_bertram_4_and_5(c=0.001):
    """Analytical figure B4 (optimal entry and maximum E[Return] vs cost, exact and approximate) and B5 (Sharpe vs rf)."""
    cs = np.linspace(1e-5, 0.01, 200)
    a, ap = (
        [M.optimal_entry(x, ALPHA, ETA) for x in cs],
        [M.optimal_entry_approx(x, ALPHA, ETA) for x in cs],
    )
    fig, ax = axes(2, w=6)
    ax[0].plot(cs, a, "k", label="numerical, eq. 13")
    ax[0].plot(cs, ap, "k--", label="approximation, eq. 14")
    ax[0].set(xlabel="c", ylabel="a", title="Optimal Trade Entry vs Trans. Costs")
    ax[1].plot(
        cs, [M.return_mean(x, -x, y, ALPHA, ETA) for x, y in zip(a, cs)], "k", label="numerical"
    )
    ax[1].plot(
        cs,
        [M.return_mean(x, -x, y, ALPHA, ETA) for x, y in zip(ap, cs)],
        "k--",
        label="approximation",
    )
    ax[1].set(xlabel="c", ylabel="mu*(a,c)", title="Max E[Return] vs Trans. Costs")
    for x in ax:
        x.legend(fontsize=8)
    save(fig, paths.REPL_F / "B4_optimal_entry_vs_cost.png")
    rfs = np.linspace(0.0005, 0.05, 150)
    a = [M.optimal_sharpe_entry(c, r, ALPHA, ETA) for r in rfs]
    fig, ax = axes(2, w=6)
    ax[0].plot(rfs, a, "k")
    ax[0].set(xlabel="rf", ylabel="a", title="Optimal Trade Entry vs Risk-free Rate")
    ax[1].plot(rfs, [M.sharpe(x, -x, c, r, ALPHA, ETA) for x, r in zip(a, rfs)], "k")
    ax[1].set(xlabel="rf", ylabel="S*(a,c,r)", title="Max Sharpe Ratio vs Risk-free Rate")
    save(fig, paths.REPL_F / "B5_sharpe_vs_riskfree.png")


def figure_returns(alpha=np.log(2) / 20, eta=np.sqrt(2 * np.log(2) / 20), c=0.1, n=4_000, dt=DT):
    """F9: E[Return] and V[Return] per unit time against the band m (a = -m): Bertram's formulas (lines) and
    simulated trades (dots, +- 2 standard errors), computed as in check_returns in scripts/03_replicate.py."""
    grid = np.linspace(0.1, 1.6, 120)
    pts = []
    for j, m in enumerate((0.25, 0.5, 0.75, 1.0, 1.25, 1.5)):
        T = M.many_trades(alpha, eta, -m, m, dt, n, SEED + 300 + j)
        L = 40 * T.mean()
        R = (2 * m - c) * np.bincount((np.cumsum(T) // L).astype(int))[:-1]
        k = len(R)
        pts.append(
            (
                m,
                R.mean() / L,
                2 * R.std() / L / np.sqrt(k),
                R.var() / L,
                2 * R.var() / L * np.sqrt(2 / k),
            )
        )
    pts = np.array(pts)
    fig, ax = axes(2)
    ax[0].plot(grid, [M.return_mean(-m, m, c, alpha, eta) for m in grid], label="Bertram's formula")
    ax[0].errorbar(pts[:, 0], pts[:, 1], pts[:, 2], fmt="o", ms=4, label="simulated")
    ax[0].set(
        xlabel="band m (a = -m), units of s",
        ylabel="E[Return] per session",
        title="F9a: expected return",
    )
    ax[1].plot(grid, [M.return_var(-m, m, c, alpha, eta) for m in grid], label="Bertram's formula")
    ax[1].errorbar(pts[:, 0], pts[:, 3], pts[:, 4], fmt="o", ms=4, label="simulated")
    ax[1].set(
        xlabel="band m (a = -m), units of s",
        ylabel="V[Return] per session",
        title="F9b: variance of return",
    )
    for a in ax:
        a.legend(fontsize=8)
    fig.suptitle(f"half-life 20 sessions, s = 1, c = {c}", fontsize=9)
    save(fig, paths.REPL_F / "F9_return_mean_variance.png")


def figure_bertram(T1):
    """F1 cycle time vs band; F2 return rate vs band (theory curves, simulated dots); F3 m* vs cost for two half-lives."""
    fig, ax = axes(3)
    m = np.linspace(0.05, 2.0, 200)
    for kappa in R["kappas"]:
        hl = np.log(2) / kappa
        ax[0].plot(m, M.expected_cycle_time(m * S, kappa, S), label=f"theory, half-life {hl:.0f}")
        t = T1[np.isclose(T1.half_life, hl)]
        ax[0].errorbar(t.m_over_s, t.simulated, 2 * t.se, fmt="o", ms=4)
    ax[0].set(
        xlabel="m / s", ylabel="E[cycle time] (sessions)", yscale="log", title="F1: cycle time"
    )
    kappa = R["kappas"][0]
    for c in (0.02, 0.1, 0.5):
        ax[1].plot(m, M.rate(m * S, kappa, S, c), label=f"c = {c} s")
        t = T1[np.isclose(T1.half_life, np.log(2) / kappa)]  # rate from the simulated trades of T1
        ax[1].plot(t.m_over_s, (2 * t.m_over_s - c) / t.simulated, "o", ms=4)
        ax[1].axvline(float(M.m_star(S, c)), ls=":", lw=0.8)
    ax[1].set(
        xlabel="m / s", ylabel="net return per session", title="F2: return rate (dots: simulated)"
    )
    costs = np.exp(np.linspace(np.log(1e-3), np.log(3), 100))
    for kappa, style in zip(R["kappas"], ("-", "--")):
        ax[2].plot(
            costs,
            [M.m_star_foc(S, c) for c in costs],
            style,
            label=f"half-life {np.log(2) / kappa:.0f}",
        )
    ax[2].set(xscale="log", xlabel="c / s", ylabel="m* / s", title="F3: optimal band vs cost")
    for a in ax:
        a.legend(fontsize=8)
    save(fig, paths.REPL_F / "F1_F3_bertram.png")


def figure_strategy(c=0.1, n_days=2000, n_paths=200, dt=1e-4):
    """F5 (sanity check, not in Bertram's paper): his strategy on simulated OU paths. (a) buys and sells on one path;
    (b) cumulative profit over many independent paths against his expected return mu t and +- 2 sigma sqrt(t)."""
    from joblib import Parallel, delayed

    alpha, eta = K20, np.sqrt(2 * K20)  # half-life 20 sessions, s = 1
    m = float(M.m_star(1.0, c))
    a = -m
    runs = Parallel(n_jobs=-1)(
        delayed(M.strategy_pnl)(alpha, eta, a, m, c, dt, n_days, SEED + 500 + i)
        for i in range(n_paths)
    )
    mu, var = M.return_mean(a, m, c, alpha, eta), M.return_var(a, m, c, alpha, eta)
    t = np.arange(1, n_days + 1)
    fig, ax = axes(2, w=7)
    price, _, buys, sells = runs[0]
    show = 400
    ax[0].plot(price[:show], lw=0.7, c="grey")
    b, s_ = buys[buys < show], sells[sells < show]
    ax[0].plot(
        b, np.full(len(b), a), "^", c="g", ms=6, label="buy at a"
    )  # trades happen intraday, at the band
    ax[0].plot(s_, np.full(len(s_), m), "v", c="r", ms=6, label="sell at m")
    for v in (a, m):
        ax[0].axhline(v, ls="--", lw=0.8)
    ax[0].set(
        xlabel="session",
        ylabel="X (end of session)",
        title=f"(a) one path: a = {a:.2f}, m = {m:.2f}, c = {c}",
    )
    pnl = np.array([r[1] for r in runs])
    for path in pnl:
        ax[1].plot(t, path, c="grey", lw=0.3, alpha=0.3)
    ax[1].plot(t, pnl.mean(0), c="k", lw=2, label=f"average of {n_paths} paths")
    ax[1].plot(t, mu * t, "r--", lw=1.5, label="Bertram: mu t")
    ax[1].plot(t, mu * t + 2 * np.sqrt(var * t), "r:", lw=1, label="mu t +- 2 sigma sqrt(t)")
    ax[1].plot(t, mu * t - 2 * np.sqrt(var * t), "r:", lw=1)
    ax[1].set(
        xlabel="session", ylabel="cumulative profit (units of s)", title="(b) cumulative profit"
    )
    for x in ax:
        x.legend(fontsize=8)
    save(fig, paths.REPL_F / "F5_strategy_on_a_path.png")


def figure_theory_vs_simulation(T1, T1b, sims):
    """F6: one cell's cycle-time distribution; every cell on the 45-degree line; the error vanishing with the step."""
    fig, ax = axes(3)
    T = sims[
        min(sims, key=lambda km: abs(km[0] - K20) + abs(km[1] - 0.5))
    ]  # the half-life 20, m = 0.5 cell
    ET = M.expected_cycle_time(0.5 * S, K20, S)
    ax[0].hist(T, bins=60, density=True, alpha=0.6, label="simulated cycles")
    ax[0].axvline(T.mean(), c="b", label=f"simulated mean {T.mean():.1f}")
    ax[0].axvline(ET, c="r", ls="--", label=f"Bertram E[T] {ET:.1f}")
    ax[0].set(xlabel="cycle time (sessions)", title="F6a: one cell, m = 0.5 s, half-life 20")
    ax[1].plot(T1.theory, T1.simulated, "o")
    lim = [T1.theory.min() * 0.8, T1.theory.max() * 1.2]
    ax[1].plot(lim, lim, "k--", lw=0.8, label="45-degree line")
    ax[1].set(
        xscale="log",
        yscale="log",
        xlabel="Bertram E[T]",
        ylabel="simulated mean",
        title="F6b: every cell, theory vs simulation",
    )
    ax[2].errorbar(T1b.dt, 100 * T1b.rel_err, 200 * T1b.se, fmt="o-")
    ax[2].axhline(0, c="k", lw=0.8)
    ax[2].set(
        xscale="log",
        xlabel="Euler step dt",
        ylabel="error (%), +- 2 se",
        title="F6c: error vanishes as dt shrinks",
    )
    for a in ax[:2]:
        a.legend(fontsize=8)
    save(fig, paths.REPL_F / "F6_theory_vs_simulation.png")


def extension_figures(run_dir):
    """Figures from saved run artifacts only; synthetic and empirical evidence stay labelled."""
    import pandas as pd
    from pathlib import Path

    run_dir = Path(run_dir)
    dest = paths.EXT_F / run_dir.name
    dest.mkdir(parents=True, exist_ok=True)
    if (run_dir / "boundary_draws.csv").exists():
        d = pd.read_csv(run_dir / "boundary_draws.csv")
        fig, ax = axes()
        ax.hist(d.lower, bins=45, alpha=0.6, density=True, label="lower boundary")
        ax.hist(d.upper, bins=45, alpha=0.6, density=True, label="upper boundary")
        ax.set(
            xlabel="Spread level (USD/barrel)",
            ylabel="Posterior density",
            title="Synthetic boundary uncertainty",
        )
        ax.legend()
        save(fig, dest / "boundary_distributions.png")
    if (run_dir / "daily_pnl.csv").exists():
        d = pd.read_csv(run_dir / "daily_pnl.csv", header=[0, 1], index_col=0, parse_dates=True)
        fig, ax = axes()
        for name in d.columns.get_level_values(0).unique():
            (d[name].sum(axis=1).cumsum() * 1000).plot(ax=ax, label=name)
        ax.set(
            xlabel="Session",
            ylabel="Cumulative net P&L (USD)",
            title="Synthetic execution check; not market evidence",
        )
        ax.legend()
        save(fig, dest / "equity.png")
    if (run_dir / "h1_summary.csv").exists():
        d = pd.read_csv(run_dir / "h1_summary.csv")
        core = d[d.design == "ou"]
        fig, ax = axes()
        for label in ("joint", "fixed"):
            ax.plot(np.arange(len(core)), core[label + "_m*_cov"], marker="o", label=label)
        ax.axhline(0.9, color="black", ls="--", label="nominal 90%")
        ax.set(
            xlabel="Core design cell",
            ylabel="Empirical coverage",
            ylim=(-0.03, 1.03),
            title="Coverage verification only"
            if core.paths.min() < 500
            else "H1 threshold coverage",
        )
        ax.legend()
        save(fig, dest / "h1_coverage.png")
    for file in run_dir.glob("*_daily_pnl.csv"):
        d = pd.read_csv(file, header=[0, 1], index_col=0, parse_dates=True)
        fig, ax = axes()
        for name in d.columns.get_level_values(0).unique():
            (d[name].sum(axis=1).cumsum() * 1000).plot(ax=ax, label=name)
        ax.set(
            xlabel="Session",
            ylabel="Combined cumulative net P&L (USD)",
            title=file.name.removesuffix("_daily_pnl.csv"),
        )
        ax.legend(fontsize=7)
        save(fig, dest / file.name.replace("_daily_pnl.csv", "_equity.png"))
    for file in run_dir.glob("*_bootstrap.csv"):
        d = pd.read_csv(file)
        d = d[(d.spread == "combined") & (d.block == 20)]
        d = d.dropna(subset=["annualized_sharpe_difference", "sharpe_ci_low", "sharpe_ci_high"])
        if d.empty:
            continue
        fig, ax = axes(w=7, h=4)
        y = np.arange(len(d))
        ax.hlines(y, d.sharpe_ci_low, d.sharpe_ci_high)
        ax.plot(d.annualized_sharpe_difference, y, "o")
        ax.axvline(0, color="black", ls="--")
        ax.set_yticks(y, d.comparison.str.replace("filter_minus_", "", regex=False))
        ax.set(
            xlabel="Annualized Sharpe difference, filter minus comparator",
            title="Synchronized 20-session moving-block intervals",
        )
        save(fig, dest / file.name.replace("_bootstrap.csv", "_intervals.png"))
    return {str(p.relative_to(paths.ROOT)): paths.file_hash(p) for p in dest.glob("*.png")}
