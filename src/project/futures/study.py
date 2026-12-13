"""Part C: the MCMC and MLE books on 2000-10 (selection period) and 2011-17 (unseen by the selection)."""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from project import evaluation as E
from project.paths import ROOT

from .engine import Engine, returns
from .select import select_flies


def run_book(period, method, cfg):
    e = Engine.for_period(period, method, cfg)
    L, T = e.run()
    L, r = returns(L, e.capital, e.hi)
    return {"L": L, "T": T, "r": r, "summary": E.book_summary(L, T, r, e.calls)}


def who_traded(Tc, Tl):
    """Each trade is "shared" if the other book held a same-side trade on the same fly-year at an overlapping time,
    otherwise "MCMC only" / "MLE only".  Trades, win rate and $ per trade of each group."""
    def label(T, O, only):
        hit = [((O.fly == r.fly) & (O.side == r.side) & (O.entry <= r.exit) & (O.exit >= r.entry)).any() for r in T.itertuples()]
        return T.assign(group=np.where(hit, "shared", only))
    T = pd.concat([label(Tc, Tl, "MCMC only").assign(book="MCMC"), label(Tl, Tc, "MLE only").assign(book="MLE")])
    return T.groupby(["book", "group"]).agg(trades=("pnl", "size"), win_rate=("pnl", lambda x: (x > 0).mean()),
                                            usd_per_trade=("pnl", "mean"), bp_per_trade=("bp", "mean"))


def part_c(cfg, periods=("train", "test"), njobs=4):
    """Selection (if the list is missing), then every (period, method) book.  Returns books, summary, comparison."""
    if not (ROOT / cfg["select"]["file"]).exists():
        select_flies(cfg)
    keys = [(p, m) for p in periods for m in ("mcmc", "mle")]
    books = dict(zip(keys, Parallel(n_jobs=njobs)(delayed(run_book)(p, m, cfg) for p, m in keys)))
    S = pd.DataFrame([dict(period=p, method=m, **b["summary"]) for (p, m), b in books.items()])
    rows = []
    for p in periods:
        d, lo, hi = E.paired_sharpe(books[(p, "mcmc")]["r"], books[(p, "mle")]["r"])
        rows.append({"period": p, "sharpe_diff": d, "ci_lo": lo, "ci_hi": hi})
        rows[-1]["who"] = who_traded(books[(p, "mcmc")]["T"], books[(p, "mle")]["T"]).assign(period=p)
    W = pd.concat([r.pop("who") for r in rows])
    return books, S, pd.DataFrame(rows), W
