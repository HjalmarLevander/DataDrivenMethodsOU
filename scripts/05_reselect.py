"""Post-hoc: annual walk-forward fly re-selection vs the fixed list (report/research_log/DECISIONS.md, 2026-12-15).

  python scripts/05_reselect.py lists      every year's list -> results/extension/tables/E_selection_by_year.csv
  python scripts/05_reselect.py validate   step 3: trade 2006-17, fixed vs annual, MCMC and MLE, lev 10, +0 and +1 tick
  python scripts/05_reselect.py oos        step 4: 2018-25 once, fixed vs annual, MCMC and MLE, lev 10 and 40

Every run is appended to the trial log (experiments/allocation/trial_log.csv) when that file exists.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from project import evaluation as E
from project import paths
from project.futures import runs
from project.futures.engine import run
from project.futures.present import WINDOWS
from project.futures.select import annual_lists

T, F = paths.EXT_T, paths.EXT_F
CFG = paths.config()["flies"]
TRIALS = paths.ROOT / "experiments/allocation/trial_log.csv"


def lists(years):
    """Each year's list, with additions, drops and turnover = (added + dropped) / 2 / list size.  Also writes every
    year's list, 2006-25, to E_selection_by_year.csv (fly, year, in or out, test statistic, p)."""
    every = annual_lists(range(2006, 2026), CFG)
    every[["year", "fly", "ticker", "sector", "t", "p", "half_life", "selected"]].round(6).to_csv(
        T / "E_selection_by_year.csv", index=False)
    A = every[every.year.isin(list(years))]
    on = {y: set(A.fly[(A.year == y) & A.selected]) for y in years}
    rows = []
    for y in years:
        prev = on.get(y - 1)
        add = len(on[y] - prev) if prev is not None else np.nan
        drop = len(prev - on[y]) if prev is not None else np.nan
        rows.append({"year": y, "scored": int((A.year == y).sum()), "selected": len(on[y]), "added": add,
                     "dropped": drop, "turnover": (add + drop) / 2 / len(on[y]) if prev is not None else np.nan})
    return pd.DataFrame(rows).set_index("year"), on


def one(start, end, mode, **settings):
    t0 = time.time()
    out = run(start, end, method="both", plot=False, select=mode, **settings)
    for o in out.values():
        o["secs"] = time.time() - t0
    return out


def log_trial(period, mode, settings, m, s, years, note):
    if not TRIALS.exists():
        return
    params = f"select_{mode}_" + "_".join(f"{k}{v}" for k, v in sorted(settings.items()))
    row = {"timestamp": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"), "method": m, "period": period, "params": params,
           "sharpe": round(s["sharpe"], 3), "trades": s["trades"], "trades_per_yr": round(s["trades"] / years, 1),
           "note": note}
    pd.DataFrame([row]).to_csv(TRIALS, mode="a", header=False, index=False)


def summary_row(o, years):
    s = o["summary"]
    return {"trades": s["trades"], "trades_yr": s["trades"] / years, "sharpe": s["sharpe"], "t": s["t"],
            "hac_t": s["hac_t"], "ret_yr": s["ret_yr"], "max_dd": s["max_dd"], "bp_trade": s["bp_trade"],
            "win": s["win"]}


def validate():
    years = range(2006, 2018)
    L, _ = lists(years)
    jobs = [(mode, slip) for mode in ("fixed", "annual") for slip in (0.0, 1.0)]
    res = Parallel(n_jobs=len(jobs))(delayed(one)(2006, 2017, mode, slip=slip) for mode, slip in jobs)
    rows = []
    for (mode, slip), out in zip(jobs, res):
        for m, o in out.items():
            rows.append({"mode": mode, "slip": slip, "method": m, **summary_row(o, len(years))})
            log_trial("2006-17", mode, {"slip": slip, "lev": 10}, m, o["summary"], len(years),
                      "post-hoc annual re-selection, step 3 validation (DECISIONS 2026-12-15)")
    R = pd.DataFrame(rows)
    R["list_size"] = np.where(R["mode"] == "annual", L.selected.mean(),
                              pd.read_csv(paths.ROOT / CFG["select"]["file"]).selected.sum())
    R["turnover_yr"] = np.where(R["mode"] == "annual", L.turnover.mean(), 0.0)
    R.round(4).to_csv(T / "E_validation_2006-17.csv", index=False)
    L.to_csv(T / "E_lists_2006-17.csv")
    with pd.option_context("display.width", 200):
        print(L.to_string(), "\n", R.round(3).to_string(index=False))


B = ("mcmc", "mle")
NOTE4 = "post-hoc annual re-selection, step 4, run once (DECISIONS 2026-12-15); fixed = frozen list"


def pnl_by_year(book):
    pnl = book["daily"].pnl.groupby(book["daily"].index.year).sum()
    return pd.concat([pnl, pd.Series({"all": pnl.sum()})])


def dropped_vs_kept(book, on):
    """Trades still open on a Jan 1 whose list no longer held their fly (the list of their signal year did), vs every
    other trade; for the dropped ones also the P&L earned from that Jan 1 on (position log)."""
    tr = book["trades"]
    code, sig, ex = tr.fly.str[:-3], tr.signal.dt.year, tr.exit.dt.year
    year = [next((y for y in range(a + 1, b + 1) if c not in on[y]), None) for c, a, b in zip(code, sig, ex)]
    tr = tr.assign(dropped=[y is not None for y in year], drop_day=pd.to_datetime([f"{y}-01-01" if y else None for y in year]))
    P = book["positions"].merge(tr.loc[tr.dropped, ["fly", "entry", "drop_day"]], on=["fly", "entry"])
    after = P[P.date >= P.drop_day].groupby(["fly", "entry"]).pnl.sum()
    tr = tr.assign(pnl_after_drop=after.reindex(pd.MultiIndex.from_frame(tr[["fly", "entry"]])).fillna(0.0).to_numpy())
    g = tr.groupby(tr.dropped.map({True: "dropped while open", False: "kept"}))
    return g.agg(trades=("pnl", "size"), pnl=("pnl", "sum"), pnl_after_drop=("pnl_after_drop", "sum"), bp=("bp", "mean"),
                 win=("pnl", lambda x: (x > 0).mean()))


def oos(stop40=2.0):
    """Step 4, run once: 2018-25, fixed vs annual, MCMC and MLE, at lev 10 (primary) and at lev 40 with stop 2 (the
    settings of the frozen 40x chart: 431 MCMC trades, $1,544,159).  The runs are kept in results/extension/runs."""
    years = range(2018, 2026)
    L, on = lists(years)
    L.to_csv(T / "E_lists_2018-25.csv")
    arms = {(mode, lev): {"select": mode, **({"stop": stop40} if lev == 40 else {})}
            for mode in ("fixed", "annual") for lev in (10, 40)}
    runs.ensure([(2018, 2025, B, st) for st in arms.values()], note=NOTE4)
    books = {(mode, lev, m): runs.at_lev(b, lev) for (mode, lev), st in arms.items()
             for m, b in runs.books(2018, 2025, **st).items()}
    R = pd.DataFrame([{"lev": lev, "stop": stop40 if lev == 40 else None, "list": mode, "method": m, "window": w,
                       **runs.rows(b, lo, hi)} for (mode, lev, m), b in books.items() for w, lo, hi in WINDOWS])
    R.round(4).to_csv(T / "E_oos_2018-25.csv", index=False)
    Y = pd.concat({(lev, mode, m): E.yearly(b["daily"], b["trades"], runs.returns(b["daily"])).assign(pnl=pnl_by_year(b))
                   for (mode, lev, m), b in books.items()}, names=["lev", "list", "method", "year"])
    Y.round(4).to_csv(T / "E_yearly_2018-25.csv")
    D = pd.concat({(lev, m): dropped_vs_kept(b, on) for (mode, lev, m), b in books.items() if mode == "annual"},
                  names=["lev", "method", "group"])
    D.round(3).to_csv(T / "E_dropped_vs_kept.csv")
    from project import plotting as P
    for lev, f in ((10, "E_equity_2018-25.png"), (40, "E_equity_2018-25_40x.png")):
        P.reselect({(mode, m): b["daily"] for (mode, lv, m), b in books.items() if lv == lev}, F / f,
                   f"max leverage {lev}x" + (f", stop {stop40:g}" if lev == 40 else ""),
                   "Post hoc: annual re-selection was added after seeing the frozen 2018-25 result")
    cols = ["trades", "sharpe", "hac_t", "ret_yr", "max_dd", "bp_trade", "win", "final"]
    with pd.option_context("display.width", 200):
        print(L.to_string(), R.set_index(["lev", "list", "method", "window"])[cols].round(3).to_string(),
              Y[["trades", "pnl", "return", "sharpe"]].unstack(["lev", "list", "method"]).round(3).to_string(),
              D.to_string(), sep="\n\n")


if __name__ == "__main__":
    paths.ensure()
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "lists":
        print(lists(range(2006, 2026))[0].to_string())
    elif what == "validate":
        validate()
    elif what == "oos":
        oos()
    else:
        raise SystemExit(__doc__)
    print("outputs in", Path(T).relative_to(paths.ROOT))
