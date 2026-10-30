"""Stage 4 (extension, preliminary): Bertram's bands with ESTIMATED parameters -- MCMC posterior vs plug-in rules.

Input:  configs/config.yaml; for part B also data/processed/ (stages 1-2).
Output: results/extension/tables/A_simulated.csv, B_crack_dev.csv and figures A_simulated.png, B_crack_equity.png.


Same engine for every policy (cost, hold <= 20, stop 4 s, next-session fills):
  oracle (true parameters, simulation only) | MLE Bertram | z = 2 on the running average (Gatev-style)
  MCMC plug-in (posterior medians) | MCMC gate (proposal eq. 4)
A: simulated OU, several half-lives and costs.  B: crack spreads, development period 2010-2017 only.
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from project import data, paths
from project import evaluation as E
from project import features as Fe
from project import models as M
from project import plotting as P

cfg = paths.config()
X = cfg["extension"]
W, REFIT, HOLD, STOP = X["window"], X["refit"], X["hold"], X["stop"]
P0, U0 = X["gate"]["p0"], X["gate"]["u0"]


def fits_for(x, anchors, c, rng, truth=None):
    """Each policy's fit at each anchor, from the trailing window ending AT the anchor (no later data)."""
    F = {p: {} for p in ("MLE Bertram", "z = 2", "MCMC plug-in", "MCMC gate")}
    if truth:
        F["oracle"] = {}
    for a in anchors:
        w = x[a - W + 1:a + 1]
        _, s, mu = M.ou_mle(w)
        F["MLE Bertram"][a] = (mu, float(M.m_star(s, c)), s, float(M.m_star(s, c)), None)
        F["z = 2"][a] = (w.mean(), 2 * w.std(), w.std(), 0.0, None)
        _, s_draws, mu_draws = M.posterior_draws(w, 400, rng)
        mu_med, s_med = np.median(mu_draws), np.median(s_draws)
        band = float(M.m_star(s_med, c))
        F["MCMC plug-in"][a] = (mu_med, band, s_med, band, None)
        gate = lambda price, side, md=mu_draws, sd=s_draws: Fe.posterior_gate(price, md, sd, c, side, P0, U0)
        F["MCMC gate"][a] = (mu_med, band, s_med, band, gate)
        if truth:
            band = float(M.m_star(truth[1], c))
            F["oracle"][a] = (truth[0], band, truth[1], band, None)
    return F


def simulated(half_life, chat, seed):
    rng = np.random.default_rng(seed)
    x = M.simulate_ou(2030, np.log(2) / half_life, 1.0, rng)
    c = chat * np.sqrt(2)
    F = fits_for(x, range(1000, 2000, REFIT), c, rng, truth=(0.0, 1.0))
    return [dict(half_life=half_life, chat=chat, policy=p, **E.stats(*E.backtest(x, f, c, HOLD, STOP)[:2]))
            for p, f in F.items()]


def crack(kind, c=0.05):
    """Each contract trades while it is the nearest eligible pair, one bundle at a time across contracts."""
    panel = pd.read_parquet(paths.PROCESSED / f"pair_{kind}.parquet")
    held = data.held_contracts(panel, 1 + HOLD + 5)
    start, end = cfg["data"]["dev"]
    held = held[(held.index >= start) & (held.index <= end)]
    days = pd.DatetimeIndex(sorted(panel.date[(panel.date >= start) & (panel.date <= end)].unique()))
    rng = np.random.default_rng(cfg["seed"])
    daily, trades, free_from = {}, {}, {}
    for month in pd.unique(held.values):                      # contracts in calendar order
        g = panel[panel.M == month].set_index("date")
        x = g.level.values
        anchors = [i for i in g.index.get_indexer(held[held == month].index)[::REFIT] if i >= W - 1]
        if not anchors:
            continue
        for p, f in fits_for(x, anchors, c, rng).items():
            first = int(g.index.searchsorted(free_from.get(p, pd.Timestamp(0)), "right"))
            pnl, tr, last = E.backtest(x, f, c, HOLD, STOP, start=first)
            pnl = pd.Series(pnl, g.index).reindex(days).fillna(0.0)
            daily[p] = daily.get(p, 0.0) + pnl
            trades.setdefault(p, []).append(tr)
            if last >= 0:
                free_from[p] = g.index[last]
    table = pd.DataFrame([dict(spread=kind, policy=p, **E.stats(daily[p].values, np.concatenate(trades[p])))
                          for p in daily])
    return table, pd.DataFrame(daily)


if __name__ == "__main__":
    paths.ensure()
    jobs = [(h, ch, 1000 * i + 100 * j + n) for i, h in enumerate(X["half_lives"])
            for j, ch in enumerate(X["chat"]) for n in range(X["n_paths"])]
    rows = Parallel(n_jobs=-1)(delayed(simulated)(*job) for job in jobs)
    A = pd.DataFrame([r for rs in rows for r in rs]).groupby(["half_life", "chat", "policy"]).mean().round(3)
    A.to_csv(paths.EXT_T / "A_simulated.csv")
    print(A.to_string())

    fig, ax = P.axes(len(X["chat"]))
    for k, chat in enumerate(X["chat"]):
        A.xs(chat, level="chat").total.unstack("policy").plot(ax=ax[k], marker="o")
        ax[k].set(title=f"c / (sqrt2 s) = {chat}", xlabel="half-life", ylabel="P&L per 1000 sessions (s)")
    P.save(fig, paths.EXT_F / "A_simulated.png")

    if (paths.PROCESSED / "pair_G.parquet").exists():
        (tg, dg), (td, dd) = crack("G"), crack("D")
        B = pd.concat([tg, td]).round(3)
        B.to_csv(paths.EXT_T / "B_crack_dev.csv", index=False)
        print(B.to_string(index=False))
        fig, ax = P.axes(2, w=7)
        for a, (name, d) in zip(ax, (("gasoline crack", dg), ("distillate crack", dd))):
            d.cumsum().plot(ax=a)
            a.axhline(0, color="k", lw=0.6)
            a.set(title=f"{name}, 2010-2017, net of $0.05/bbl", ylabel="cumulative P&L, $/bbl per bundle")
        P.save(fig, paths.EXT_F / "B_crack_equity.png")
