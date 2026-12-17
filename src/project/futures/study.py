"""Part C: the MCMC and MLE books on 2000-10 (selection period) and 2011-17 (unseen by the selection)."""
import numpy as np
import pandas as pd

from project import evaluation as E
from project.paths import ROOT

from . import runs
from .select import select_flies
from .universe import SECTOR

YEARS = {"train": (2000, 2010), "test": (2011, 2017)}


def who_traded(Tc, Tl):
    """Each trade is "shared" if the other book held a same-side trade on the same fly-year at an overlapping time,
    otherwise "MCMC only" / "MLE only".  Trades, win rate and $ per trade of each group."""
    def label(T, O, only):
        hit = [((O.fly == r.fly) & (O.side == r.side) & (O.entry <= r.exit) & (O.exit >= r.entry)).any() for r in T.itertuples()]
        return T.assign(group=np.where(hit, "shared", only))
    T = pd.concat([label(Tc, Tl, "MCMC only").assign(book="MCMC"), label(Tl, Tc, "MLE only").assign(book="MLE")])
    return T.groupby(["book", "group"]).agg(trades=("pnl", "size"), win_rate=("pnl", lambda x: (x > 0).mean()),
                                            usd_per_trade=("pnl", "mean"), bp_per_trade=("bp", "mean"))


def trade_list(book, period):
    """One row per trade, to share: market, dates, size, and $ P&L before and after costs.  Costs (commission and
    slippage) are paid half at the fill, half at the exit; the fill day's only entry in the position log is that first
    half, so a trade's round trip is twice it (exact unless a margin call cut the position: these runs have none)."""
    T, P = book["trades"], book["positions"]
    half = P[P.date == P.entry].groupby(["fly", "entry"]).pnl.sum()
    cost = -2 * half.reindex(pd.MultiIndex.from_arrays([T.fly, T.entry])).to_numpy()
    market = T.fly.str.split("[").str[0]
    return pd.DataFrame({
        "period": period, "market": market, "sector": market.map(SECTOR), "fly": T.fly,
        "side": np.where(T.side > 0, "long", "short"), "signal_date": T.signal.dt.date, "entry_date": T.entry.dt.date,
        "exit_date": T.exit.dt.date, "sessions_held": T.hold, "exit_reason": T.why, "lots": T.lots,
        "notional_usd": T.notional.round(2), "pnl_before_costs_usd": (T.pnl + cost).round(2), "costs_usd": cost.round(2),
        "pnl_usd": T.pnl.round(2), "return_bp": T.bp.round(3), "vote": T.vote, "half_life_sessions": T.hl.round(2)})


def part_c(cfg, periods=("train", "test"), njobs=4):
    """Selection (if the list is missing), then every (period, method) book, from the saved runs (project.futures.runs).
    Returns books, summary, comparison."""
    if not (ROOT / cfg["select"]["file"]).exists():
        select_flies(cfg)
    runs.ensure([(*YEARS[p], ("mcmc", "mle"), {}) for p in periods], njobs=njobs, note="part C")
    books = {}
    for p in periods:
        for m, b in runs.books(*YEARS[p]).items():
            L, T, r = b["daily"], b["trades"], runs.returns(b["daily"])
            books[(p, m)] = {"L": L, "T": T, "r": r, "summary": E.book_summary(L, T, r, b["calls"]),
                             "yearly": E.yearly(L, T, r), "list": trade_list(b, f"{YEARS[p][0]}-{YEARS[p][1]}"),
                             "calls": b["calls"]}
    S = pd.DataFrame([dict(period=p, method=m, **b["summary"]) for (p, m), b in books.items()])
    rows = []
    for p in periods:
        d, lo, hi = E.paired_sharpe(books[(p, "mcmc")]["r"], books[(p, "mle")]["r"])
        rows.append({"period": p, "sharpe_diff": d, "ci_lo": lo, "ci_hi": hi})
        rows[-1]["who"] = who_traded(books[(p, "mcmc")]["T"], books[(p, "mle")]["T"]).assign(period=p)
    W = pd.concat([r.pop("who") for r in rows])
    return books, S, pd.DataFrame(rows), W


def stop_curve(T, G, L, ks, capital=1e6):
    """Calibrate a stop from ONE stop-free run: replay its trades with a stop at each k (exit at the next close once X
    has moved against the trade by k x its distance to mu at the fill).  A stop only ends a trade early, so each
    stopped trade simply loses the P&L it earned after the stop exit; everything else is unchanged.  Approximation:
    capital freed by a stop is not reused.  Returns one row per k: Sharpe, return, max drawdown, stopped trades."""
    paths = {f"{g['fly']}'{str(g['year'])[2:]}": g for g in G}
    rows = []
    for k in ks:
        pnl, stopped, kept = L.pnl.copy(), 0, []
        for r in T.itertuples():
            g = paths[r.fly]
            x, d = g["y1"] - g["y2"], g["date"]
            f, e = (int(np.searchsorted(d, np.datetime64(t))) for t in (r.entry, r.exit))
            x0, dist, end = x[f], abs(r.mu - x[f]), e
            if k is not None and dist > 0:
                last = e - 1 if r.why == "target" else e      # a target exit was scheduled at the close before e
                hit = np.flatnonzero(r.side * (x[f + 1:last] - x0) <= -k * dist)
                if len(hit):
                    end = f + 1 + hit[0] + 1                  # flagged at a close, closed at the next
                    stopped += 1
                    lost = r.side * np.diff(x[end:e + 1]) * r.pv * r.lots
                    lost = pd.Series(lost, index=pd.to_datetime(d[end + 1:e + 1])).reindex(pnl.index).fillna(0.0)
                    pnl -= lost
            kept.append(r.pnl - (r.side * (x[e] - x[end]) * r.pv * r.lots))
        eq = capital + pnl.cumsum()
        ret = pnl / eq.shift().fillna(capital)
        rows.append({"stop": "none" if k is None else k, "stopped": stopped, "trades": len(T),
                     "sharpe": E.sharpe(ret), "ret_yr": ret.mean() * 252, "max_dd": -(eq / eq.cummax() - 1).min(),
                     "worst_trade": min(kept), "pnl": pnl.sum()})
    return pd.DataFrame(rows)
