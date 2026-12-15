"""Figures for the replication (results/replication/figures). Called once from scripts/03_replicate.py."""
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import models as M
from . import paths

cfg = paths.config()
R = cfg["replication"]
S, DT, N, SEED = R["s"], R["dt"], R["n_cycles"], cfg["seed"]
K20 = np.log(2) / 20
ETA20 = np.sqrt(2 * np.log(2) / 20)   # unit stationary sd at half-life 20
ALPHA, ETA = 180.9670, 0.1538            # Bertram's example parameters


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def axes(n=1, w=5.5, h=4.0):
    fig, ax = plt.subplots(1, n, figsize=(w * n, h))
    return fig, ax


def replication_figures(T1, T1b, sims, rng):
    """Every replication figure: F0-F9 (our checks) and B1-B5 (Bertram's Figures 1-5)."""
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
    ax[2].plot(grid, np.exp(-grid ** 2 / 2) / np.sqrt(2 * np.pi), c="r", label="N(0, s^2)")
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
            ax[j].plot(t, M.ou_from_brownian(W, alpha, eta, dt=dt), lw=0.8,
                       label=f"alpha = {alpha} (half-life {np.log(2) / alpha:.0f})")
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
    fig, ax = axes(2, w=6)
    ax[0].plot(cs, a, "k", label="numerical, eq. 13")
    ax[0].plot(cs, ap, "k--", label="approximation, eq. 14")
    ax[0].set(xlabel="c", ylabel="a", title="Optimal Trade Entry vs Trans. Costs")
    ax[1].plot(cs, [M.return_mean(x, -x, y, ALPHA, ETA) for x, y in zip(a, cs)], "k", label="numerical")
    ax[1].plot(cs, [M.return_mean(x, -x, y, ALPHA, ETA) for x, y in zip(ap, cs)], "k--", label="approximation")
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


def figure_returns(alpha=K20, eta=ETA20, c=0.1, n=4_000, dt=DT):
    """F9: E[Return] and V[Return] per unit time against the band m (a = -m): Bertram's formulas (lines) and
    simulated trades (dots, +- 2 standard errors), computed as in check_returns in scripts/03_replicate.py."""
    grid = np.linspace(0.1, 1.6, 120)
    pts = []
    for j, m in enumerate((0.25, 0.5, 0.75, 1.0, 1.25, 1.5)):
        T = M.many_trades(alpha, eta, -m, m, dt, n, SEED + 300 + j)
        L = 40 * T.mean()
        R = (2 * m - c) * np.bincount((np.cumsum(T) // L).astype(int))[:-1]
        k = len(R)
        pts.append((m, R.mean() / L, 2 * R.std() / L / np.sqrt(k), R.var() / L, 2 * R.var() / L * np.sqrt(2 / k)))
    pts = np.array(pts)
    fig, ax = axes(2)
    ax[0].plot(grid, [M.return_mean(-m, m, c, alpha, eta) for m in grid], label="Bertram's formula")
    ax[0].errorbar(pts[:, 0], pts[:, 1], pts[:, 2], fmt="o", ms=4, label="simulated")
    ax[0].set(xlabel="band m (a = -m), units of s", ylabel="E[Return] per session", title="F9a: expected return")
    ax[1].plot(grid, [M.return_var(-m, m, c, alpha, eta) for m in grid], label="Bertram's formula")
    ax[1].errorbar(pts[:, 0], pts[:, 3], pts[:, 4], fmt="o", ms=4, label="simulated")
    ax[1].set(xlabel="band m (a = -m), units of s", ylabel="V[Return] per session", title="F9b: variance of return")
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
    ax[0].set(xlabel="m / s", ylabel="E[cycle time] (sessions)", yscale="log", title="F1: cycle time")
    kappa = R["kappas"][0]
    for c in (0.02, 0.1, 0.5):
        ax[1].plot(m, M.rate(m * S, kappa, S, c), label=f"c = {c} s")
        t = T1[np.isclose(T1.half_life, np.log(2) / kappa)]                    # rate from the simulated trades of T1
        ax[1].plot(t.m_over_s, (2 * t.m_over_s - c) / t.simulated, "o", ms=4)
        ax[1].axvline(float(M.m_star(S, c)), ls=":", lw=0.8)
    ax[1].set(xlabel="m / s", ylabel="net return per session", title="F2: return rate (dots: simulated)")
    costs = np.exp(np.linspace(np.log(1e-3), np.log(3), 100))
    for kappa, style in zip(R["kappas"], ("-", "--")):
        ax[2].plot(costs, [M.m_star_foc(S, c) for c in costs], style, label=f"half-life {np.log(2) / kappa:.0f}")
    ax[2].set(xscale="log", xlabel="c / s", ylabel="m* / s", title="F3: optimal band vs cost")
    for a in ax:
        a.legend(fontsize=8)
    save(fig, paths.REPL_F / "F1_F3_bertram.png")


def figure_strategy(c=0.1, n_days=2000, n_paths=200, dt=1e-4):
    """F5 (sanity check, not in Bertram's paper): his strategy on simulated OU paths. (a) buys and sells on one path;
    (b) cumulative profit over many independent paths against his expected return mu t and +- 2 sigma sqrt(t)."""
    from joblib import Parallel, delayed
    alpha, eta = K20, np.sqrt(2 * K20)                       # half-life 20 sessions, s = 1
    m = float(M.m_star(1.0, c))
    a = -m
    runs = Parallel(n_jobs=-1)(delayed(M.strategy_pnl)(alpha, eta, a, m, c, dt, n_days, SEED + 500 + i) for i in range(n_paths))
    mu, var = M.return_mean(a, m, c, alpha, eta), M.return_var(a, m, c, alpha, eta)
    t = np.arange(1, n_days + 1)
    fig, ax = axes(2, w=7)
    price, _, buys, sells = runs[0]
    show = 400
    ax[0].plot(price[:show], lw=0.7, c="grey")
    b, s_ = buys[buys < show], sells[sells < show]
    ax[0].plot(b, np.full(len(b), a), "^", c="g", ms=6, label="buy at a")         # trades happen intraday, at the band
    ax[0].plot(s_, np.full(len(s_), m), "v", c="r", ms=6, label="sell at m")
    for v in (a, m):
        ax[0].axhline(v, ls="--", lw=0.8)
    ax[0].set(xlabel="session", ylabel="X (end of session)", title=f"(a) one path: a = {a:.2f}, m = {m:.2f}, c = {c}")
    pnl = np.array([r[1] for r in runs])
    for path in pnl:
        ax[1].plot(t, path, c="grey", lw=0.3, alpha=0.3)
    ax[1].plot(t, pnl.mean(0), c="k", lw=2, label=f"average of {n_paths} paths")
    ax[1].plot(t, mu * t, "r--", lw=1.5, label="Bertram: mu t")
    ax[1].plot(t, mu * t + 2 * np.sqrt(var * t), "r:", lw=1, label="mu t +- 2 sigma sqrt(t)")
    ax[1].plot(t, mu * t - 2 * np.sqrt(var * t), "r:", lw=1)
    ax[1].set(xlabel="session", ylabel="cumulative profit (units of s)", title="(b) cumulative profit")
    for x in ax:
        x.legend(fontsize=8)
    save(fig, paths.REPL_F / "F5_strategy_on_a_path.png")


def figure_theory_vs_simulation(T1, T1b, sims):
    """F6: one cell's cycle-time distribution; every cell on the 45-degree line; the error vanishing with the step."""
    fig, ax = axes(3)
    T = sims[min(sims, key=lambda km: abs(km[0] - K20) + abs(km[1] - 0.5))]       # the half-life 20, m = 0.5 cell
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
    ax[2].set(xscale="log", xlabel="Euler step dt", ylabel="error (%), +- 2 se", title="F6c: error vanishes as dt shrinks")
    for a in ax[:2]:
        a.legend(fontsize=8)
    save(fig, paths.REPL_F / "F6_theory_vs_simulation.png")




def extension_a(A, chats, path):
    fig, ax = axes(len(chats))
    for k, chat in enumerate(chats):
        A.xs(chat, level="chat").total.unstack("policy").plot(ax=ax[k], marker="o")
        ax[k].set(title=f"c / (sqrt2 s) = {chat}", xlabel="half-life", ylabel="P&L per 1000 sessions (s)")
    save(fig, path)


def extension_b(dg, dd, path):
    fig, ax = axes(2, w=7)
    for a, (name, d) in zip(ax, (("gasoline crack", dg), ("distillate crack", dd))):
        d.cumsum().plot(ax=a)
        a.axhline(0, color="k", lw=0.6)
        a.set(title=f"{name}, 2010-2017, net of $0.05/bbl", ylabel="cumulative P&L, $/bbl per bundle")
    save(fig, path)


def extension_c(books, split, path):
    """Equity of the MCMC and MLE books, train then test.  books: {(period, method): daily log}."""
    fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True, height_ratios=(2, 1))
    for m, col in (("mcmc", "#2a78d6"), ("mle", "#eb6834")):
        L = [books[(p, m)] for p in ("train", "test") if (p, m) in books]
        for k, d in enumerate(L):
            eq = d.equity / 1e6
            ax[0].plot(eq.index, eq, color=col, lw=1.3, label=m.upper() if k == 0 else None)
            ax[1].plot(d.index, d.gross / d.equity, color=col, lw=0.8)
    for a in ax:
        a.axvline(split, color="#52514e", lw=0.8, ls="--")
        a.grid(alpha=0.3)
    for x, name in ((0.02, "2000-10: selection (in sample)"), (0.62, "2011-17: validation")):
        ax[0].text(x, 0.96, name + r", starts at \$1M", transform=ax[0].transAxes, va="top", color="#52514e")
    ax[0].set(ylabel=r"equity, \$M")
    ax[1].set(ylabel="gross / equity")
    ax[0].legend(frameon=False, loc="center left")
    save(fig, path)


def book_run(books, title, path):
    """One engine run: equity, drawdown, gross leverage and margin used, per book.  books: {method: daily log}."""
    fig, ax = plt.subplots(4, 1, figsize=(10, 9), sharex=True, height_ratios=(2.2, 1, 1, 1))
    for m, d in books.items():
        col = {"mcmc": "#2a78d6", "mle": "#eb6834"}[m]
        eq = d.equity
        ax[0].plot(d.index, eq / 1e6, color=col, lw=1.3, label=m.upper())
        ax[1].plot(d.index, 100 * (eq / eq.cummax() - 1), color=col, lw=0.8)
        ax[2].plot(d.index, d.gross / eq, color=col, lw=0.8)
        ax[3].plot(d.index, 100 * d.maint / eq, color=col, lw=0.8)
    for a, lab in zip(ax, ("equity, $M", "drawdown, %", "gross / equity", "margin used, % of equity")):
        a.set_ylabel(lab)
        a.grid(alpha=0.3)
    ax[0].legend(frameon=False)
    ax[0].set_title(title, loc="left")
    save(fig, path)


def sensitivity(V, S, path, ours_vote=0.5, ours_W=0.05):
    """Part D: the MCMC book on 2000-10 as the vote (V) and the size per trade (S) change.  One row per setting."""
    blue, orange, ink = "#257de0", "#f47230", "#52514e"
    fig, ax = plt.subplots(2, 2, figsize=(11, 7.5))
    panels = ((ax[0, 0], V, "vote", "sharpe", "Sharpe", "vote: share of posterior draws beyond the band", ours_vote),
              (ax[0, 1], V, "vote", "ret_yr", "return / yr, %", "vote: share of posterior draws beyond the band", ours_vote),
              (ax[1, 0], S, "W", "sharpe", "Sharpe", "size per trade, % of the full book (10x cap)", ours_W))
    for a, D, x, y, ylab, xlab, ours in panels:
        k = 100 if y == "ret_yr" else 1
        xs = D[x] * (100 if x == "W" else 1)
        a.plot(xs, D[y] * k, color=blue, lw=2, marker="o", ms=8, zorder=2)
        row = D[np.isclose(D[x], ours)].iloc[0]
        a.plot(row[x] * (100 if x == "W" else 1), row[y] * k, "o", ms=11, color=orange, mec="white", mew=2, zorder=3)
        a.annotate(f"ours {row[y] * k:.2f}" if y == "sharpe" else f"ours {row[y] * k:.1f}%",
                   (row[x] * (100 if x == "W" else 1), row[y] * k), textcoords="offset points", xytext=(10, -18),
                   color=ink, fontsize=9, bbox={"fc": "white", "ec": "none", "pad": 1})
        a.set(xlabel=xlab, ylabel=ylab)
    a = ax[1, 1]
    a.plot(S.max_dd * 100, S.ret_yr * 100, color=blue, lw=2, marker="o", ms=8, zorder=2)
    for _, r in S.iterrows():
        mine = np.isclose(r.W, ours_W)
        if mine:
            a.plot(r.max_dd * 100, r.ret_yr * 100, "o", ms=11, color=orange, mec="white", mew=2, zorder=3)
        a.annotate(f"{r.W * 100:.3g}% / trade" + (" (ours)" if mine else ""), (r.max_dd * 100, r.ret_yr * 100),
                   textcoords="offset points", xytext=(10, -14), color=ink, fontsize=9,
                   bbox={"fc": "white", "ec": "none", "pad": 1})
    a.set(xlabel="max drawdown, %", ylabel="return / yr, %", title="size per trade: return vs drawdown")
    for a in ax.flat:
        a.grid(alpha=0.25)
        a.spines[["top", "right"]].set_visible(False)
    ax[0, 0].set_title("vote", loc="left")
    ax[1, 0].set_title("size per trade", loc="left")
    fig.suptitle("MCMC book, 2000-10 (selection period only), $1M, 10x cap", x=0.01, ha="left")
    save(fig, path)


COL = {"mcmc": "#2a78d6", "mle": "#eb6834"}            # MCMC blue, MLE orange in every figure
INK, MUTED = "#000000", "#6b6b6b"
LIST_STYLE = {"fixed": ("-", "frozen list (chosen on data <= 2017)"), "annual": ("--", "re-selected each Jan 1 (post hoc)")}


def esc(text):
    """Dollar signs printed as dollar signs (two of them would start matplotlib's math mode)."""
    return str(text).replace("$", r"\$")


def drawdown(eq, start):
    """Drawdown from the running peak, the starting equity counting as the first peak."""
    return eq / np.maximum(eq.cummax(), start) - 1


def present(fig, path):
    """Presentation figures: transparent background, black text."""
    fig.tight_layout()
    fig.savefig(path, dpi=200, transparent=True)
    plt.close(fig)


def tidy(ax):
    for a in np.atleast_1d(ax).flat:
        a.grid(alpha=0.25)
        a.spines[["top", "right"]].set_visible(False)


def reselect(books, path, what, note=None, transparent=False):
    """Post-hoc re-selection, 2018-25: equity and drawdown, frozen list (solid) vs annual re-selection (dashed), per
    book.  books: {(list, book): daily log}; what: the sizing, for the titles; note: a line above the panels."""
    fig, ax = plt.subplots(2, 2, figsize=(12, 6.5), sharex=True, height_ratios=(2, 1))
    if note:
        fig.suptitle(note, x=0.01, ha="left", color=INK, fontsize=11)
    for j, m in enumerate(("mcmc", "mle")):
        for lst, (ls, lab) in LIST_STYLE.items():
            eq = books[(lst, m)].equity
            ax[0, j].plot(eq.index, eq / 1e6, color=COL[m], ls=ls, lw=1.4, label=lab)
            ax[1, j].plot(eq.index, 100 * drawdown(eq, 1e6), color=COL[m], ls=ls, lw=0.9)
        ax[0, j].set_title(f"{m.upper()}, \\$1M, {what}", loc="left")
        for a in ax[:, j]:
            a.axvline(pd.Timestamp("2021-01-01"), color=MUTED, lw=0.8, ls=":")
        ax[0, j].legend(frameon=False, loc="upper left")
    ax[0, 0].set_ylabel(r"equity, \$M")
    ax[1, 0].set_ylabel("drawdown, %")
    tidy(ax)
    (present if transparent else save)(fig, path)


# ------------------------------------------------------------------------------------ part P: the presentation figures
def results_table(columns, rows, title, path, note=None, colors=None):
    """A results table as a picture: one column per book.  columns: {header: {key: value}}; rows: [(key, label,
    format)]; colors: {header: colour} for a short rule under each header."""
    import textwrap
    n, k, line = len(rows), len(columns), 0.32
    w = 2.6 + 1.5 * k
    notes = textwrap.wrap(note, int(w * 15)) if note else []
    h = 1.2 + line * n + 0.3 + 0.2 * len(notes)
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, w), ylim=(0, h))
    ax.axis("off")
    ax.text(0.15, h - 0.25, esc(title), fontsize=12, fontweight="bold", va="top", color=INK)
    y = h - 0.85                                                    # header line
    xs = [2.6 + 1.5 * (i + 1) - 0.15 for i in range(k)]
    for x, head in zip(xs, columns):
        ax.text(x, y, esc(head), ha="right", va="center", fontsize=10.5, fontweight="bold", color=INK)
        if colors and head in colors:
            ax.plot([x - 0.75, x], [y - 0.17, y - 0.17], color=colors[head], lw=2.5, solid_capstyle="butt")
    ax.plot([0.15, w - 0.15], [y - 0.27, y - 0.27], color=INK, lw=0.8)
    for i, (key, label, fmt) in enumerate(rows):
        yy = y - 0.27 - line * (i + 0.5)
        ax.text(0.15, yy, esc(label), va="center", fontsize=10, color=INK)
        for x, col in zip(xs, columns.values()):
            v = col.get(key)
            ax.text(x, yy, "" if v is None or pd.isna(v) else esc(fmt.format(v)), ha="right", va="center",
                    fontsize=10, color=INK)
    yb = y - 0.27 - line * n - 0.05
    ax.plot([0.15, w - 0.15], [yb, yb], color=INK, lw=0.8)
    for j, text in enumerate(notes):
        ax.text(0.15, yb - 0.12 - 0.2 * j, esc(text), va="top", fontsize=8, color=INK)
    fig.savefig(path, dpi=200, transparent=True)
    plt.close(fig)


def equity_dd(books, title, path):
    """P2: equity (top) and drawdown (bottom) of the MCMC and MLE books, each max drawdown marked and labelled.
    books: {book: daily equity of $1M invested at the period start}."""
    fig, ax = plt.subplots(2, 1, figsize=(9, 5.6), sharex=True, height_ratios=(2, 1))
    for k, (m, eq) in enumerate(books.items()):
        ax[0].plot(eq.index, eq / 1e6, color=COL[m], lw=1.4, label=m.upper())
        dd = 100 * drawdown(eq, 1e6)
        t = dd.idxmin()
        ax[1].plot(dd.index, dd, color=COL[m], lw=0.9)
        ax[1].plot(t, dd[t], "o", color=COL[m], ms=6, mec="white", mew=1.2, zorder=3)
        ax[1].plot(0.012, 0.09 + 0.15 * k, "o", color=COL[m], ms=6, transform=ax[1].transAxes)
        ax[1].text(0.025, 0.09 + 0.15 * k, f"{m.upper()} max drawdown {-dd[t]:.1f}% ({t:%b %Y}), marked",
                   transform=ax[1].transAxes, va="center", fontsize=9, color=INK)
    ax[0].axhline(1, color=MUTED, lw=0.7)
    lo = min(100 * drawdown(eq, 1e6).min() for eq in books.values())
    ax[1].set_ylim(lo * 1.6, -lo * 0.08)
    ax[0].set_ylabel(r"equity, \$M")
    ax[1].set_ylabel("drawdown, %")
    ax[0].set_title(esc(title), loc="left", color=INK)
    ax[0].legend(frameon=False, loc="upper left")
    tidy(ax)
    present(fig, path)


def vote_sweep(V, path):
    """P3: Sharpe and net bp per trade of the MCMC book against the vote, one line per period; 0.5 was chosen."""
    col = {"2000-10": "#00a888", "2011-17": "#6a4ce2", "2018-20": "#e24d8b"}
    lab = {"2000-10": "2000-10, in sample (vote chosen here)", "2011-17": "2011-17, validation",
           "2018-20": "2018-20, out of sample: shown for information;\nvote was fixed at 0.5 before OOS"}
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for a, y, ylab in ((ax[0], "sharpe", "Sharpe"), (ax[1], "bp_trade", "net bp / trade")):
        for p, d in V.groupby("period"):
            a.plot(d.vote, d[y], color=col[p], lw=2, marker="o", ms=6, label=lab[p],
                   ls="--" if p == "2018-20" else "-")
        a.axvline(0.5, color=MUTED, lw=0.9, ls=":")
        a.text(0.505, 0.02, "chosen: 0.5", transform=a.get_xaxis_transform(), fontsize=9, color=INK)
        a.set(xlabel="vote: share of posterior draws beyond the band", ylabel=ylab)
    fig.suptitle("MCMC book at each vote (10x, base cost)", x=0.01, ha="left", color=INK)
    tidy(ax)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.savefig(path, dpi=200, transparent=True)
    plt.close(fig)


def trade_groups(W, path):
    """P4: net bp per trade of the trades both books made (each book's side) and of the trades only one made."""
    groups = [("MCMC", "shared"), ("MLE", "shared"), ("MCMC", "MCMC only"), ("MLE", "MLE only")]
    names = ["shared, MCMC side", "shared, MLE side", "MCMC only", "MLE only"]
    per = list(dict.fromkeys(W.period))
    fig, ax = plt.subplots(1, len(per), figsize=(5.6 * len(per), 3.4), squeeze=False)
    for a, p in zip(ax[0], per):
        d = W[W.period == p].set_index(["book", "group"])
        for i, (key, nm) in enumerate(zip(groups, names)):
            r = d.loc[key]
            a.barh(i, r.bp_per_trade, color=COL[key[0].lower()], alpha=0.55 if key[1] == "shared" else 1.0, height=0.62)
            a.text(max(r.bp_per_trade, 0) + 0.4, i, f"{r.trades:.0f} trades, win {r.win_rate:.0%}", va="center",
                   fontsize=9, color=INK)
        a.set_yticks(range(len(groups)), names)
        a.invert_yaxis()
        a.axvline(0, color=INK, lw=0.7)
        a.set(xlabel="net bp / trade", title=p)
        a.set_xlim(min(0, W.bp_per_trade.min()) * 1.15, W.bp_per_trade.max() * 1.6)
    fig.suptitle("Trades both books made (shared: same fly-year, same side, overlapping in time) and trades only one "
                 "book made", x=0.01, ha="left", color=INK, fontsize=11)
    tidy(ax)
    present(fig, path)


def cost_lines(C, path):
    """P6a: Sharpe at +0, +1 and +2 ticks per contract per side, MCMC and MLE."""
    per = list(dict.fromkeys(C.period))
    fig, ax = plt.subplots(1, len(per), figsize=(4.6 * len(per), 3.4), squeeze=False, sharey=True)
    for a, p in zip(ax[0], per):
        d = C[C.period == p].pivot(index="ticks", columns="method", values="sharpe")
        for m in d:
            other = d.drop(columns=m).iloc[:, 0]
            a.plot(d.index, d[m], color=COL[m.lower()], lw=2, marker="o", ms=6, label=m)
            for x, y, o in zip(d.index, d[m], other):
                a.annotate(f"{y:.2f}", (x, y), xytext=(0, 7 if y >= o else -13), textcoords="offset points",
                           ha="center", fontsize=8.5, color=INK)
        a.axhline(0, color=INK, lw=0.7)
        a.set(xticks=(0, 1, 2), xlabel="extra ticks per contract per side", title=p,
              ylim=(min(0, C.sharpe.min()) - 0.35, C.sharpe.max() + 0.3), xlim=(-0.3, 2.3))
    ax[0, 0].set_ylabel("Sharpe")
    ax[0, 0].legend(frameon=False)
    fig.suptitle("Sharpe with extra slippage (10x)", x=0.01, ha="left", color=INK, fontsize=11)
    tidy(ax)
    present(fig, path)


def sectors(S, path):
    """P6b: each sector's share of the 2018-25 P&L and the Sharpe of its contribution, MCMC and MLE."""
    order = S.groupby("sector").pnl.sum().sort_values(ascending=False).index
    fig, ax = plt.subplots(1, 2, figsize=(11, 0.42 * len(order) + 1.4), sharey=True)
    for j, m in enumerate(("MCMC", "MLE")):
        d = S[S.method == m].set_index("sector").reindex(order)
        y = np.arange(len(order)) + (j - 0.5) * 0.38
        ax[0].barh(y, 100 * d.share, height=0.36, color=COL[m.lower()], label=m)
        ax[1].barh(y, d.sharpe, height=0.36, color=COL[m.lower()])
    for a, lab in ((ax[0], "share of the book's P&L, %"), (ax[1], "Sharpe of the sector's contribution")):
        a.axvline(0, color=INK, lw=0.7)
        a.set_xlabel(lab)
    ax[0].set_yticks(range(len(order)), order)
    ax[0].invert_yaxis()
    ax[0].legend(frameon=False)
    fig.suptitle("2018-25, frozen list, 10x, by sector", x=0.01, ha="left", color=INK)
    tidy(ax)
    present(fig, path)


def example_fly(T, dates, x, fly, path):
    """P6d: one fly-year: its value, each trade's entry, frozen centre (the exit target) and exit."""
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(dates, x, color=MUTED, lw=1.0, label="fly value (leg1 - 2 leg2 + leg3)")
    s = pd.Series(x, index=dates)
    for k, r in enumerate(T.itertuples()):
        e, q = pd.Timestamp(r.entry), pd.Timestamp(r.exit)
        ax.plot([e, q], [r.mu, r.mu], color=COL["mcmc"], lw=2.2, solid_capstyle="butt",
                label="frozen centre: the exit target" if k == 0 else None)
        ax.plot(e, r.x_entry, "^" if r.side > 0 else "v", color=COL["mcmc"], ms=8, mec="white", zorder=3,
                label="entry (up: long, down: short)" if k == 0 else None)
        ax.plot(q, s.asof(q), "o", color=INK, ms=5, zorder=3, label="exit" if k == 0 else None)
    ax.set(ylabel="fly value, price points", title=f"{fly}: {len(T)} MCMC trades, net P&L \\${T.pnl.sum():,.0f}")
    ax.legend(frameon=False, fontsize=8.5, loc="best")
    tidy(ax)
    present(fig, path)
