"""Where do MCMC and MLE disagree, and who is right?  Uses results/stage2/trades.csv (run 05_stage2.py first).

1. Every MLE trade is "shared" if MCMC held a same-side trade on the same fly and contract year at an overlapping time,
   otherwise "MLE only" (MCMC stayed out); same for MCMC trades.  Win rate and USD per trade of each group.
2. For every MLE trade: the share of the 500 posterior draws that agreed with it on its decision day (the close before
   the fill).  One posterior walk per fly-year re-creates the votes; it calls the sampler every session where the engine
   calls it only on flat days, so a vote can differ by a few points from the engine's.
Writes results/stage2/mcmc_vs_mle.{csv,png}.  About 10 minutes on 6 cores (NJOBS).
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from project.futures import engine as E, universe as U
from project.futures.mcmc import SeqMH
from project.models import m_star
from project.online import pair_terms
from project.paths import RESULTS

OUT, NJOBS = RESULTS / "stage2", int(os.environ.get("NJOBS", 6))
MC, ML = "#2a78d6", "#eb6834"


def votes(tk, flies):
    """Posterior vote (short share, long share) at every tradable close, keyed by (fly, year, fill date)."""
    info, px, rows = U.contracts(tk), U.prices(tk), []
    for spec in U.flies(tk, U.liquid(info, px)):
        if spec.code not in flies:
            continue
        insts = U.instances(spec, info, px)
        for g in insts:
            earlier = [e for e in insts if e["date"][-1] < g["date"][0]]
            if not earlier:
                continue
            S = sum(pair_terms((e["y1"] - e["y2"])[:-1], (e["y1"] - e["y2"])[1:]).sum(0) for e in earlier)
            S = S * min(1.0, E.PRIOR_N / S[0])
            post, y, rng = SeqMH((S[2] / S[0], np.sqrt(max(S[4] / S[0] - (S[2] / S[0]) ** 2, 1e-12)))), g["y1"] - g["y2"], np.random.default_rng(g["year"])
            for t in range(1, len(y)):
                S = S + pair_terms(y[t - 1:t], y[t:t + 1])[0]
                if t < E.START or t + 1 >= len(y) or g["dte"][t + 1] > E.LAST or not g["ok"][t]:
                    continue
                post.S[0] = S
                k, s, mu = (a[0] for a in post.draws(E.ND, rng))
                z = (y[t] - mu) / m_star(s, 2 * E.COST * (abs(g["y1"][t]) + abs(g["y2"][t])))
                rows.append(dict(fly=spec.code, year=g["year"], entry=pd.Timestamp(g["date"][t + 1]),
                                 vote_short=np.nanmean(z >= 1), vote_long=np.nanmean(z <= -1)))
    return rows


def label(T):
    other = {"mcmc": "mle", "mle": "mcmc"}
    def shared(r):
        o = T[(T.method == other[r.method]) & (T.fly == r.fly) & (T.year == r.year) & (T.side == r.side)]
        return ((o.entry <= r.exit) & (o.exit >= r.entry)).any()
    return np.where([shared(r) for r in T.itertuples()], "shared", np.where(T.method == "mle", "MLE only", "MCMC only"))


def main():
    T = pd.read_csv(OUT / "trades.csv", parse_dates=["entry", "exit"])
    T["period"] = np.where(T.entry <= U.SPLIT, "2000-10", "2011-17")
    T["group"] = label(T)
    sel = pd.read_csv(OUT / "selection.csv").query("selected")
    V = pd.DataFrame(sum(Parallel(n_jobs=NJOBS)(delayed(votes)(tk, set(g.fly)) for tk, g in sel.groupby("ticker")), []))
    T = T.merge(V, on=["fly", "year", "entry"], how="left")
    T["agree"] = np.where(T.side < 0, T.vote_short, T.vote_long)
    T.to_csv(OUT / "mcmc_vs_mle.csv", index=False)

    stats = lambda x: pd.Series(dict(trades=len(x), win_rate=(x.usd > 0).mean(), usd_per_trade=x.usd.mean(),
                                     avg_win=x.usd[x.usd > 0].mean(), avg_loss=x.usd[x.usd <= 0].mean()))
    print("1. TRADES BY WHO TOOK THEM\n", T.groupby(["method", "group", "period"]).apply(stats).round(2).to_string())
    M = T[T.method == "mle"].dropna(subset=["agree"]).copy()
    M["agreement"] = pd.cut(M.agree, [-0.01, 0.3, 0.5, 0.7, 1.0], labels=["<30%", "30-50%", "50-70%", ">=70%"])
    A = M.groupby(["agreement", "period"], observed=True).apply(stats)
    print("\n2. MLE TRADES BY POSTERIOR AGREEMENT ON THE DECISION DAY\n", A.round(2).to_string())

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for a, (title, frame, keys) in zip(ax, (
            ("MLE's trades: did MCMC take them too?", T[T.method == "mle"], ["shared", "MLE only"]),
            ("MLE's trades by share of posterior draws agreeing", M.assign(group=M.agreement.astype(str)), ["<30%", "30-50%", "50-70%", ">=70%"]))):
        for j, (p, alpha) in enumerate((("2000-10", 1.0), ("2011-17", 0.5))):
            g = frame[frame.period == p].groupby("group").apply(stats).reindex(keys)
            x = np.arange(len(keys)) + (j - 0.5) * 0.38
            a.bar(x, g.win_rate, 0.36, color=ML, alpha=alpha, label=p)
            for xi, w, n, u in zip(x, g.win_rate, g.trades, g.usd_per_trade):
                if np.isfinite(w):
                    a.text(xi, w + 0.01, f"{w:.0%}\n${u:,.0f}\nn={int(n)}", ha="center", fontsize=7)
        a.set(xticks=range(len(keys)), xticklabels=keys, ylim=(0, 1), ylabel="win rate (labels: win rate, $ per trade, trades)", title=title)
        a.axhline(0.5, color="#52514e", lw=0.6, ls=":")
        a.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "mcmc_vs_mle.png", dpi=130)


if __name__ == "__main__":
    main()
