"""Part P: the presentation's numbers, read from the saved engine runs (project.futures.runs).

Every main output uses the frozen config: $1M, 10x max leverage, base cost, MCMC vote 0.5, MLE k = 1.
scripts/04_extend.py (part P) writes the tables and figures to results/extension/presentation/.

P1  results by period, MCMC and MLE            P4  trades both books made vs one book only
P2  equity and drawdown by period              P5  frozen list vs annual re-selection, 2018-25 (post hoc)
P3  MCMC vote sweep                            P6  appendix: a costs, b sectors, c leverage, d one fly-year
"""
import numpy as np
import pandas as pd

from project import evaluation as E

from . import runs
from .study import who_traded

B = ("mcmc", "mle")
VOTES = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
TICKS = (0.0, 1.0, 2.0)
PERIODS = {   # name: (label, years of the run, window of that run or None for all of it)
    "2000-10": ("in sample: flies selected here", (2000, 2010), None),
    "2011-17": ("validation", (2011, 2017), None),
    "2018-20": ("pre-registered out of sample", (2018, 2020), None),
    "2018-25": ("frozen list, extended", (2018, 2025), None),
    "2021-25": ("frozen list, sub-period of the 2018-25 run", (2018, 2025), ("2021-01-01", "2025-12-31")),
}
WINDOWS = (("2018-20", "2018-01-01", "2020-12-31"), ("2021-25", "2021-01-01", "2025-12-31"), ("2018-25", None, None))
SWEEP, COST = ((2000, 2010), (2011, 2017), (2018, 2020)), ((2011, 2017), (2018, 2020))
ROWS = (("trades", "trades", "{:.0f}"), ("sharpe", "Sharpe", "{:.2f}"), ("ret_yr", "return / yr", "{:.1%}"),
        ("max_dd", "max drawdown", "{:.1%}"), ("avg_gross", "avg gross leverage", "{:.1f}x"),
        ("peak_gross", "peak gross leverage", "{:.1f}x"), ("peak_margin", "peak margin used", "{:.1%}"),
        ("calls", "margin calls", "{:.0f}"), ("hac_t", "HAC t (daily mean)", "{:.2f}"),
        ("bp_trade", "bp / trade", "{:.1f}"), ("win", "win rate", "{:.0%}"), ("final", "final equity", "${:,.0f}"))
KEYS = [k for k, _, _ in ROWS]


def name(years):
    return f"{years[0]}-{str(years[1])[2:]}"


def periods(oos):
    """The P1 periods: up to 2017, plus 2018 on with oos."""
    return [p for p, (_, y, _) in PERIODS.items() if oos or y[1] <= 2017]


def jobs(oos):
    """Every engine run part P reads: each period (both books), the vote sweep (MCMC) and +1, +2 ticks."""
    keep = [y for y in dict.fromkeys(PERIODS[p][1] for p in periods(oos))]
    sweep = [y for y in SWEEP if oos or y[1] <= 2017]
    cost = [y for y in COST if oos or y[1] <= 2017]
    return ([(*y, B, {}) for y in keep] + [(*y, ("mcmc",), {"vote": v}) for y in sweep for v in VOTES]
            + [(*y, B, {"slip": s}) for y in cost for s in TICKS if s])


def p1(oos):
    """P1: one row per period and book."""
    out = []
    for p in periods(oos):
        label, years, w = PERIODS[p]
        for m, bk in runs.books(*years).items():
            out.append({"period": p, "label": label, "method": m.upper(), **runs.rows(bk, *(w or (None, None)))})
    return pd.DataFrame(out)


def p2(p):
    """P2: {book: daily equity of $1M invested at the start of period p}."""
    _, years, w = PERIODS[p]
    out = {}
    for m, bk in runs.books(*years).items():
        L, r = bk["daily"], runs.returns(bk["daily"])
        if w:
            L, r = L.loc[w[0]:w[1]], r.loc[w[0]:w[1]]
        out[m] = L.equity * runs.CAPITAL / (L.equity.iloc[0] / (1 + r.iloc[0]))
    return out


def p3(oos):
    """P3: the MCMC book at each vote, per period; 0.5 is the setting chosen on 2000-10."""
    out = []
    for y in [y for y in SWEEP if oos or y[1] <= 2017]:
        for v in VOTES:
            r = runs.rows(runs.books(*y, ("mcmc",), vote=v)["mcmc"])
            out.append({"period": name(y), "vote": v, "chosen": v == 0.5,
                        **{k: r[k] for k in ("trades", "sharpe", "ret_yr", "max_dd", "hac_t", "bp_trade", "win")}})
    return pd.DataFrame(out)


def p4(oos):
    """P4, 2000-10 and 2018-20: trades both books made (shared, each book's side) vs one book only."""
    out = []
    for p in [q for q in ("2000-10", "2018-20") if q in periods(oos)]:
        bk = runs.books(*PERIODS[p][1])
        out.append(who_traded(bk["mcmc"]["trades"], bk["mle"]["trades"]).reset_index().assign(period=p))
    return pd.concat(out)[["period", "book", "group", "trades", "bp_per_trade", "win_rate", "usd_per_trade"]]


def annual_books():
    """{(list, book): the 2018-25 run} for the frozen list and the annual re-selection (scripts/05_reselect.py)."""
    return {(lst, m): bk for lst in ("fixed", "annual") for m, bk in runs.books(2018, 2025, select=lst).items()}


def p5():
    """P5 (post hoc): frozen list vs annual re-selection, on windows of the two 2018-25 runs."""
    return pd.DataFrame([{"window": w, "list": "frozen" if lst == "fixed" else "annual", "method": m.upper(),
                          **runs.rows(bk, lo, hi)} for (lst, m), bk in annual_books().items() for w, lo, hi in WINDOWS])


def p6a(oos):
    """P6a: the books at +0, +1 and +2 ticks per contract per side."""
    return pd.DataFrame([{"period": name(y), "ticks": s, "method": m.upper(),
                          **{k: v for k, v in runs.rows(bk).items() if k in ("trades", "sharpe", "ret_yr", "bp_trade")}}
                         for y in COST if oos or y[1] <= 2017 for s in TICKS
                         for m, bk in runs.books(*y, slip=s).items()])


def sector(fly):
    from .universe import SECTOR
    return SECTOR[fly.split("[")[0]]


def p6b():
    """P6b, 2018-25: each sector's trades, P&L, share of the book's P&L, net bp / trade, and the Sharpe of its
    contribution to the book's daily return (its P&L over the book's equity at the previous close)."""
    out = []
    for m, bk in runs.books(2018, 2025).items():
        L, P, T = bk["daily"], bk["positions"], bk["trades"]
        prev = L.equity.shift().fillna(runs.CAPITAL)
        by = P.groupby([P.fly.map(sector), "date"]).pnl.sum().unstack(0).reindex(L.index).fillna(0.0)
        Ts = T.groupby(T.fly.map(sector))
        for s in by:
            out.append({"method": m.upper(), "sector": s, "trades": Ts.size().get(s, 0), "pnl": by[s].sum(),
                        "share": by[s].sum() / L.pnl.sum(), "bp_trade": Ts.bp.mean().get(s, np.nan),
                        "sharpe": E.sharpe(by[s] / prev)})
    return pd.DataFrame(out).sort_values(["method", "pnl"], ascending=[True, False])


def p6b_without_dairy():
    """P6b: the 2018-25 rows without dairy.  The 2017 list holds no dairy fly, so this is the book itself (checked)."""
    out = []
    for m, bk in runs.books(2018, 2025).items():
        if (bk["positions"].fly.map(sector) == "dairy").any():
            raise ValueError("the 2018-25 book trades dairy: removing it needs a run without it")
        out.append({"method": m.upper(), **runs.rows(bk)})
    return pd.DataFrame(out)


def p6c():
    """P6c (post hoc): the 2018-25 books at 10x, 20x and 40x max leverage, every position x lev / 10."""
    return pd.DataFrame([{"lev": lev, "method": m.upper(), **runs.rows(runs.at_lev(bk, lev))}
                         for m, bk in runs.books(2018, 2025).items() for lev in (10, 20, 40)])


def p6d():
    """P6d: one fly-year of the 2011-17 MCMC book, chosen by rule: of the fly-years whose total P&L lies in the middle
    fifth (40th-60th percentile), the one with the most trades (ties: closest to the median).
    Returns (its trades, its dates, its fly value)."""
    from project.paths import config

    from . import universe as U
    T = runs.books(2011, 2017, ("mcmc",))["mcmc"]["trades"]
    F = T.groupby("fly").agg(trades=("pnl", "size"), pnl=("pnl", "sum"))
    lo, hi = F.pnl.quantile([0.4, 0.6])
    mid = F[F.pnl.between(lo, hi)].assign(gap=lambda f: (f.pnl - F.pnl.median()).abs())
    fly = mid.sort_values(["trades", "gap"], ascending=[False, True]).index[0]
    G, _, _ = U.load(("2010-12-31", "2017-12-31"), config()["flies"], [fly.split("[")[0]])
    g = next(g for g in G if f"{g['fly']}'{str(g['year'])[2:]}" == fly)
    return T[T.fly == fly], pd.to_datetime(g["date"]), g["y1"] - g["y2"]
