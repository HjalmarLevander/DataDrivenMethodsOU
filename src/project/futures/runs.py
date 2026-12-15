"""Engine runs saved once and reused by every table and figure (results/extension/runs/, not in git).

    books(start, end, methods=("mcmc", "mle"), **settings) -> {method: Book}

runs the books for fly-years expiring in start..end with the given settings (anything `engine.run` accepts, e.g.
vote=0.3, slip=1.0, select="annual", stop=2.0), unless a saved copy made under the same configuration exists.
A setting at its config value is the same run as leaving it out.  Every run made is appended to the trial log
(experiments/allocation/trial_log.csv, when that file exists).
Book = dict(daily, trades, positions, calls).  A saved run is matched on the years, the settings and a hash of the
`flies` config, not on the code: after changing the engine, delete the folder (`make clean-runs`).

    rows(book, lo=None, hi=None)  -> the presentation's results rows for the whole run or the window lo..hi
    at_lev(book, lev)             -> the same book with every position x lev / 10 (engine.scaled)
"""
import hashlib
import json

import numpy as np
import pandas as pd

from project import evaluation as E
from project import paths

from .engine import SETTINGS, scaled

DIR = paths.RESULTS / "extension" / "runs"
CFG = paths.config()["flies"]
CAPITAL = CFG["book"]["capital"]
TRIALS = paths.ROOT / "experiments" / "allocation" / "trial_log.csv"


def changed(settings):
    """The settings that differ from the config (a setting at its config value names the same run as leaving it out)."""
    unknown = set(settings) - set(SETTINGS)
    if unknown:
        raise ValueError(f"unknown settings {sorted(unknown)}; choose from {', '.join(SETTINGS)}")
    return {k: v for k, v in settings.items() if CFG[SETTINGS[k][0]][SETTINGS[k][1]] != v}


def key(start, end, settings):
    return f"{start}-{end}" + "".join(f"_{k}{v}" for k, v in sorted(settings.items()))


# Config keys added after runs were saved, at the value that leaves the engine unchanged: kept out of the stamp so the
# saved runs stay valid.  A run that sets one carries it in its settings, and so in its key and stamp.
LATER = {("rule", "market_stop"): None, ("rule", "market_timeout"): 252}


def _stamp(settings):
    cfg = {s: {n: v for n, v in sec.items() if LATER.get((s, n), object()) != v} if isinstance(sec, dict) else sec
           for s, sec in CFG.items()}
    blob = json.dumps({"flies": cfg, "settings": settings}, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def _files(k, m):
    return {part: DIR / f"{k}_{m}_{part}.csv" for part in ("daily", "trades", "positions")} | {"meta": DIR / f"{k}_{m}.json"}


def _saved(k, m, settings):
    f = _files(k, m)
    if not all(p.exists() for p in f.values()):
        return None
    meta = json.loads(f["meta"].read_text())
    if meta["stamp"] != _stamp(settings):
        return None
    return {"daily": pd.read_csv(f["daily"], index_col=0, parse_dates=True),
            "trades": pd.read_csv(f["trades"], parse_dates=["signal", "entry", "exit", "worst_day"]),
            "positions": pd.read_csv(f["positions"], parse_dates=["date", "entry"]),
            "calls": [pd.Timestamp(d) for d in meta["calls"]]}


def log_trial(start, end, m, settings, summary, note):
    if not TRIALS.exists():
        return
    params = "_".join(f"{k}{v}" for k, v in sorted(settings.items())) or "config"
    row = {"timestamp": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"), "method": m, "period": f"{start}-{end}",
           "params": params, "sharpe": round(summary["sharpe"], 3), "trades": summary["trades"],
           "trades_per_yr": round(summary["trades"] / (end - start + 1), 1), "note": note}
    pd.DataFrame([row]).to_csv(TRIALS, mode="a", header=False, index=False)


def books(start, end, methods=("mcmc", "mle"), note="", **settings):
    """The saved books, running the engine for any that are missing (both methods in one run when both are)."""
    settings = changed(settings)
    k = key(start, end, settings)
    out = {m: _saved(k, m, settings) for m in methods}
    missing = [m for m, b in out.items() if b is None]
    if missing:
        from .engine import run
        DIR.mkdir(parents=True, exist_ok=True)
        res = run(start, end, method="both" if len(missing) == 2 else missing[0], plot=False, **settings)
        for m in missing:
            o, f = res[m], _files(k, m)
            o["daily"].to_csv(f["daily"])
            o["trades"].to_csv(f["trades"], index=False)
            o["positions"].to_csv(f["positions"], index=False)
            f["meta"].write_text(json.dumps({"stamp": _stamp(settings), "start": start, "end": end, "settings": settings,
                                             "calls": [str(pd.Timestamp(c[0]).date()) for c in o["calls"]]}))
            log_trial(start, end, m, settings, o["summary"], note or "saved run (results/extension/runs)")
            out[m] = _saved(k, m, settings)
    return out


def missing(start, end, methods, settings):
    st = changed(settings)
    return any(_saved(key(start, end, st), m, st) is None for m in methods)


def ensure(jobs, njobs=4, note=""):
    """Run every missing (start, end, methods, settings[, note]) job, njobs at a time, in the order given."""
    from joblib import Parallel, delayed
    todo = [(*j, note)[:5] for j in jobs if missing(*j[:4])]
    if todo:
        print(f"running {len(todo)} engine runs ({njobs} at a time); saved runs are reused", flush=True)
        Parallel(n_jobs=min(njobs, len(todo)))(delayed(books)(s, e, ms, nt, **st) for s, e, ms, st, nt in todo)


def returns(daily):
    """Daily returns of the book; the first day against the starting capital."""
    eq = daily.equity
    return eq.pct_change().fillna(eq.iloc[0] / CAPITAL - 1)


def rows(book, lo=None, hi=None):
    """The results rows for the run, or for its window lo..hi (dates inclusive): returns, drawdown and leverage on the
    window's days, trades that closed in it, and final equity of $1M invested at its start."""
    L, T = book["daily"], book["trades"]
    r = returns(L)
    lo = pd.Timestamp(lo) if lo is not None else L.index[0]
    hi = pd.Timestamp(hi) if hi is not None else L.index[-1]
    w = (L.index >= lo) & (L.index <= hi)
    Lw, rw = L[w], r[w]
    start = Lw.equity.iloc[0] / (1 + rw.iloc[0])                     # equity at the close before the window
    eq = Lw.equity
    Tw = T[(T.exit >= lo) & (T.exit <= hi)]
    calls = [c for c in book["calls"] if lo <= c <= hi]
    return {"trades": len(Tw), "sharpe": E.sharpe(rw), "ret_yr": rw.mean() * 252,
            "max_dd": -(eq / np.maximum(eq.cummax(), start) - 1).min(),
            "avg_gross": (Lw.gross / eq).mean(), "peak_gross": (Lw.gross / eq).max(),
            "peak_margin": (Lw.maint / eq).max(), "calls": len(calls), "hac_t": E._hac(rw.to_numpy()),
            "bp_trade": Tw.bp.mean() if len(Tw) else np.nan, "win": (Tw.pnl > 0).mean() if len(Tw) else np.nan,
            "final": CAPITAL * eq.iloc[-1] / start}


def at_lev(book, lev):
    """The book with every position x lev / book.lev (engine.scaled): returns x lev / 10, Sharpe unchanged, trades and
    positions in the scaled book's dollars.  Margin calls are not re-simulated: `calls` becomes the days on which the
    scaled book's maintenance margin would exceed its equity (a call)."""
    s = lev / CFG["book"]["lev"]
    if s == 1:
        return book
    L, T, _, P = scaled(book["daily"], book["trades"], returns(book["daily"]), s, CAPITAL, book["positions"])
    return {"daily": L, "trades": T, "positions": P, "calls": list(L.index[L.maint > L.equity])}
