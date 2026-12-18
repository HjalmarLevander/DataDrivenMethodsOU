"""Figures: the replication (scripts/03_replicate.py) and the extension (scripts/04_extend.py, engine runs)."""
import matplotlib
import numpy as np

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


def book_run(books, title, path):
    """One engine run: equity, drawdown, gross leverage and margin used, per book.  books: {method: daily log}."""
    fig, ax = plt.subplots(4, 1, figsize=(10, 9), sharex=True, height_ratios=(2.2, 1, 1, 1))
    for m, d in books.items():
        col = COL[m]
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


COL = {"mcmc": "#2a78d6", "mle": "#eb6834", "mle0": "#1a9e77"}   # MCMC blue, MLE orange, MLE with beta = 0 green
NAMES = {"mcmc": "MCMC", "mle": "MLE", "mle0": "MLE, no β"}
INK, MUTED = "#000000", "#6b6b6b"


def esc(text):
    """Dollar signs printed as dollar signs (two of them would start matplotlib's math mode)."""
    return str(text).replace("$", r"\$")


def drawdown(eq, start):
    """Drawdown from the running peak, the starting equity counting as the first peak."""
    return eq / np.maximum(eq.cummax(), start) - 1


def present(fig, path):
    """Slide figures: transparent background, black text."""
    fig.tight_layout()
    fig.savefig(path, dpi=200, transparent=True)
    plt.close(fig)


def tidy(ax):
    for a in np.atleast_1d(ax).flat:
        a.grid(alpha=0.25)
        a.spines[["top", "right"]].set_visible(False)


def equity_dd(books, title, path):
    """Equity (top) and drawdown (bottom) of each book, each max drawdown marked.  books: {book: daily equity}."""
    fig, ax = plt.subplots(2, 1, figsize=(9, 5.6), sharex=True, height_ratios=(2, 1))
    for k, (m, eq) in enumerate(books.items()):
        ax[0].plot(eq.index, eq / 1e6, color=COL[m], lw=1.4, label=NAMES[m])
        dd = 100 * drawdown(eq, 1e6)
        t = dd.idxmin()
        ax[1].plot(dd.index, dd, color=COL[m], lw=0.9)
        ax[1].plot(t, dd[t], "o", color=COL[m], ms=6, mec="white", mew=1.2, zorder=3)
        ax[1].plot(0.012, 0.09 + 0.15 * k, "o", color=COL[m], ms=6, transform=ax[1].transAxes)
        ax[1].text(0.025, 0.09 + 0.15 * k, f"{NAMES[m]} max drawdown {-dd[t]:.1f}% ({t:%b %Y}), marked",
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


def _canvas(w, h, title):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, w), ylim=(0, h))
    ax.axis("off")
    ax.text(0.15, h - 0.22, esc(title), fontsize=12, fontweight="bold", va="top", color=INK)
    return fig, ax


def year_table(Y, cols, title, path, note=""):
    """A by-year table as a picture.  Y: {book key: table indexed by year, last row "all"}; cols: [(key, label,
    format)].  One book: one column per key.  Several: a column per book under each key, with the book's colour."""
    books, years = list(Y), list(next(iter(Y.values())).index)
    n, line, cw, lw, gap = len(years), 0.3, 0.82, 0.8, 0.22
    k = len(books)
    w = lw + k * cw * len(cols) + gap * (len(cols) - 1) + 0.3
    h = 1.6 + line * (n + 1) - (0.3 if k == 1 else 0)
    fig, ax = _canvas(w, h, title)
    y1 = h - 0.72
    y2 = y1 if k == 1 else h - 1.02
    xs = []
    for j, (_, lab, _) in enumerate(cols):
        g = lw + j * (k * cw + gap)
        ax.text(g + k * cw / 2 + 0.05 if k > 1 else g + cw, y1, esc(lab), ha="center" if k > 1 else "right",
                va="center", fontsize=10, fontweight="bold", color=INK)
        if k > 1:
            ax.plot([g + 0.1, g + k * cw], [y1 - 0.13] * 2, color=INK, lw=0.6)
        for i, m in enumerate(books):
            x = g + (i + 1) * cw
            if k > 1:
                ax.text(x, y2, NAMES[m], ha="right", va="center", fontsize=8.5, color=INK)
                ax.plot([x - 0.45, x], [y2 - 0.13] * 2, color=COL[m], lw=2.2, solid_capstyle="butt")
            xs.append((x, m, j))
    ax.text(0.15, y2, "year", va="center", fontsize=10.5, fontweight="bold", color=INK)
    ax.plot([0.15, w - 0.15], [y2 - 0.22] * 2, color=INK, lw=0.8)
    for i, yr in enumerate(years):
        last = i == n - 1
        yy = y2 - 0.22 - line * (i + 0.5) - (0.08 if last else 0)
        if last:
            ax.plot([0.15, w - 0.15], [yy + line / 2 + 0.02] * 2, color=INK, lw=0.6)
        wt = "bold" if last else "normal"
        ax.text(0.15, yy, str(yr), va="center", fontsize=10, fontweight=wt, color=INK)
        for x, m, j in xs:
            key, _, f = cols[j]
            ax.text(x, yy, f.format(Y[m].loc[yr, key]), ha="right", va="center", fontsize=10, fontweight=wt, color=INK)
    ax.text(0.15, 0.12, esc(note), fontsize=8, va="bottom", color=INK)
    fig.savefig(path, dpi=200, transparent=True)
    plt.close(fig)


def table(header, rows, title, path, note="", widths=None):
    """A plain table as a picture: the first column left-aligned, the rest right-aligned, the last row in bold."""
    k = len(header)
    widths = widths or [2.4] + [1.4] * (k - 1)
    W, line = sum(widths) + 0.3, 0.32
    h = 1.15 + line * len(rows) + 0.3 + (0.22 if note else 0)
    fig, ax = _canvas(W, h, title)
    lefts = [0.15 + sum(widths[:i]) for i in range(k)]
    xs = [left + (0 if i == 0 else w - 0.1) for i, (left, w) in enumerate(zip(lefts, widths))]
    y = h - 0.8
    for i, (x, hd) in enumerate(zip(xs, header)):
        ax.text(x, y, esc(hd), ha="left" if i == 0 else "right", va="center", fontsize=10, fontweight="bold", color=INK)
    ax.plot([0.15, W - 0.15], [y - 0.22] * 2, color=INK, lw=0.8)
    for r, row in enumerate(rows):
        yy = y - 0.22 - line * (r + 0.5)
        last = r == len(rows) - 1
        if last:
            ax.plot([0.15, W - 0.15], [yy + line / 2] * 2, color=MUTED, lw=0.5)
        for i, (x, v) in enumerate(zip(xs, row)):
            ax.text(x, yy, esc(v), ha="left" if i == 0 else "right", va="center", fontsize=9.5, color=INK,
                    fontweight="bold" if last else None)
    yb = y - 0.22 - line * len(rows) - 0.05
    ax.plot([0.15, W - 0.15], [yb, yb], color=INK, lw=0.8)
    if note:
        ax.text(0.15, yb - 0.12, esc(note), va="top", fontsize=8, color=INK)
    fig.savefig(path, dpi=200, transparent=True)
    plt.close(fig)


def cost_lines(C, path, books=("mcmc", "mle")):
    """Sharpe against extra slippage, one panel per period, each book's break-even tick level in the legend."""
    periods = list(dict.fromkeys(C.period))
    fig, ax = plt.subplots(1, len(periods), figsize=(5.2 * len(periods), 3.8), squeeze=False, sharey=True)
    for a, p in zip(ax[0], periods):
        for m in books:
            g = C[(C.period == p) & (C.book == NAMES[m])]
            b, ex = g.break_even_ticks.iloc[0], g.extrapolated.iloc[0]
            a.plot(g.ticks, g.sharpe, color=COL[m], lw=2, marker="o", ms=6,
                   label=f"{NAMES[m]}: break-even {b:.2f}" + (" (extrap.)" if ex else ""))
            if np.isfinite(b) and b <= g.ticks.max() + 0.5:
                a.plot(b, 0, "x" if ex else "o", color=COL[m], ms=8, mew=2, mfc="white")
        a.legend(frameon=False, fontsize=8.5, title="ticks at Sharpe 0", title_fontsize=8.5)
        a.axhline(0, color=INK, lw=0.7)
        a.set(xticks=sorted(set(C.ticks)), xlabel="extra ticks per contract per side", title=p,
              ylim=(min(0, C.sharpe.min()) - 0.35, C.sharpe.max() + 0.35))
    ax[0, 0].set_ylabel("Sharpe")
    tidy(ax)
    fig.suptitle("Execution cost sensitivity: band cost frozen, only the fills get worse", x=0.01, ha="left",
                 fontsize=11)
    present(fig, path)


def bars(D, title, ylabel, path, fmt="{:,.1f}", colors=None):
    """Grouped bars: one group per row of D, one bar per column (a book's name takes the book's colour)."""
    colors = colors or [COL[next(k for k, v in NAMES.items() if v == c)] for c in D.columns]
    fig, ax = plt.subplots(figsize=(max(5.0, 0.6 * len(D) * len(D.columns) + 1.5), 3.8))
    w = 0.8 / len(D.columns)
    x = np.arange(len(D))
    for j, (c, col) in enumerate(zip(D.columns, colors)):
        hb = ax.bar(x + (j - (len(D.columns) - 1) / 2) * w, D[c], w * 0.95, color=col, label=c)
        if len(D) <= 8:
            ax.bar_label(hb, [fmt.format(v) for v in D[c]], fontsize=8.5, padding=2)
    ax.set_xticks(x, [str(i) for i in D.index])
    ax.axhline(0, color=INK, lw=0.6)
    ax.set(ylabel=ylabel)
    ax.set_title(esc(title), loc="left", color=INK)
    if len(D.columns) > 1:
        ax.legend(frameon=False)
    tidy(ax)
    present(fig, path)
