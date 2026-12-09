"""Stage 2: MCMC-posterior Bertram bands vs the MLE plug-in on AR(1)-selected futures butterflies (data <= 2017).

1. every butterfly of the universe (project.futures.universe), contract years built from futspread's data;
2. select flies whose 2000-10 contract years reject a random walk at p < 0.001 (project.futures.select);
3. trade them 2000-2017 with the MCMC posterior and with the MLE plug-in (project.futures.engine);
4. report 2000-10 (the selection period) and 2011-17 (unseen by the selection): one lot per signal, then a $1M book
   sized to 10% volatility on 2000-10, no compounding.
Writes results/stage2/{selection,trades,summary}.csv and equity.png.  Needs futspread on the path and its data
(FUTSPREAD_ROOT).  About 10 minutes on 6 cores (NJOBS).
Options: --vote 0.6 sets the share of posterior draws that must agree (default engine.VOTE = 0.7); a non-default vote
writes to results/stage2_vote60/ etc. so the committed results stay untouched.
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from futspread.universe import POINT_VALUE
from joblib import Parallel, delayed

from project.futures import engine, select, universe as U
from project.paths import RESULTS

NJOBS, CAP, VOL = int(os.environ.get("NJOBS", 6)), 1e6, 0.10
PERIODS = {"2000-10": pd.bdate_range("2000-01-01", "2010-12-31"), "2011-17": pd.bdate_range("2011-01-01", "2017-12-31")}
METHODS = {"mcmc": ("MCMC posterior", "#2a78d6"), "mle": ("MLE plug-in", "#eb6834")}


def ticker_flies(tk):
    info, px = U.contracts(tk), U.prices(tk)
    out = []
    for spec in U.flies(tk, U.liquid(info, px)):
        insts = U.instances(spec, info, px)
        s = select.score(spec.code, insts) if len(insts) >= 3 else None
        if s:
            out.append((dict(fly=spec.code, ticker=tk, sector=U.SECTOR[tk], **s), insts))
    return out


def trade(code, insts, method, vote):
    engine.VOTE = vote                                                    # set inside the worker process
    d, t = engine.run(code, insts, method)
    pv = POINT_VALUE[code.split("[")[0]]
    d = ((d.pnl - d.cost) * pv).rename("usd").reset_index().assign(fly=code, method=method)
    return d, t.assign(fly=code, method=method, usd=t.net * pv) if len(t) else t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vote", type=float, default=engine.VOTE, help="share of the 500 draws that must agree (0-1)")
    vote = ap.parse_args().vote
    OUT = RESULTS / ("stage2" if vote == engine.VOTE else f"stage2_vote{round(vote * 100)}")
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"MCMC vote threshold: {vote:.0%}  ->  {OUT}")
    found = sum(Parallel(n_jobs=NJOBS)(delayed(ticker_flies)(tk) for tk in U.TICKERS), [])
    sel = pd.DataFrame([f for f, _ in found]).assign(selected=lambda x: x.p < select.P_MAX)
    sel.to_csv(OUT / "selection.csv", index=False)
    insts = {f["fly"]: i for f, i in found if f["p"] < select.P_MAX}
    print(f"{len(sel)} flies scored on 2000-10, {len(insts)} selected (p < {select.P_MAX}):")
    print(sel[sel.selected].groupby("sector").size().to_string())

    res = Parallel(n_jobs=NJOBS)(delayed(trade)(c, i, m, vote) for c, i in insts.items() for m in METHODS)
    D, T = pd.concat([r[0] for r in res]), pd.concat([r[1] for r in res])
    T.to_csv(OUT / "trades.csv", index=False)

    rows, fig = [], plt.figure(figsize=(8, 4.2))
    for m, (name, col) in METHODS.items():
        s = D[D.method == m].groupby("date").usd.sum().reindex(pd.bdate_range("2000-01-01", "2017-12-31"), fill_value=0.0)
        k = VOL * CAP / (s[:"2010"].std() * np.sqrt(252))                      # lots per signal, fixed on 2000-10
        for p, days in PERIODS.items():
            x, t = k * s.reindex(days), T[(T.method == m) & (T.entry >= days[0]) & (T.entry <= days[-1])]
            e = CAP + x.cumsum()
            rows.append(dict(method=name, period=p, trades=len(t), win_rate=(t.usd > 0).mean(), sharpe=x.mean() / x.std() * np.sqrt(252),
                             profit_per_year_on_1M=x.mean() * 252, max_drawdown_pct=(e.cummax() - e).max() / CAP * 100,
                             lots_per_signal=k))
        eq = CAP + k * s.cumsum()
        plt.plot(eq.index, eq / 1e6, color=col, lw=1.5, label=f"{name}: ${eq.iloc[-1] / 1e6:.2f}M at end 2017")
    plt.axhline(1, color="#52514e", lw=0.6)
    plt.axvline(U.SPLIT, color="#52514e", lw=0.8, ls="--")
    plt.text(U.SPLIT, plt.ylim()[1], "  2011-17: not used for selection", va="top", fontsize=8, color="#52514e")
    plt.title(f"{len(insts)} AR(1)-selected butterflies, MCMC vote {vote:.0%}, $1M sized to 10% vol on 2000-10", fontsize=10)
    plt.ylabel("equity, $M")
    plt.legend(loc="upper left", frameon=False)
    plt.tight_layout()
    plt.savefig(OUT / "equity.png", dpi=130)
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "summary.csv", index=False)
    print(R.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
