"""Parts C-H of the extension: every number on the slides, computed from the saved engine runs (runs.py).

Books   mcmc (the MCMC posterior), mle (maximum likelihood of the same running-vol model) and mle0 (plain AR(1)
        maximum likelihood, beta = 0).  Settings: configs/config.yaml, sections flies (the strategy) and report.
Scale   results are shown at report.lev (40x): the 10x book with every position x 4 (runs.at_lev, exact).  Leverage
        only scales return and drawdown; the trades, Sharpe ratios and t-statistics are those of the 10x book.
Periods train 2000-10 (flies and vote chosen here), validation 2011-17 (keep, slippage allowance and exit chosen
        here), oos 2018-25 (run on the frozen rule); registered 2018-20 is the out-of-sample test written down before it.
"""
import numpy as np
import pandas as pd

from project import evaluation as E
from project.paths import config

from . import runs
from .universe import MARKET, SECTOR

REP = config()["report"]
LEV = REP["lev"]
PERIODS = {name: tuple(years) for name, years in REP["periods"].items()}
NAME = {"mcmc": "MCMC", "mle": "MLE", "mle0": "MLE, no β"}
BOOKS = tuple(NAME)
TICKS = tuple(float(t) for t in REP["ticks"])
SIZING = tuple(REP["sizing"]["years"])
RISK_10X = REP["sizing"]["risk"] * config()["flies"]["book"]["lev"] / LEV   # the same trades in the 10x book
BOOT = REP["bootstrap"]


def jobs():
    """Every engine run the slides read: (start, end, books, settings)."""
    tr, va, oos = PERIODS["train"], PERIODS["validation"], PERIODS["oos"]
    return ([(*y, BOOKS, {}) for y in PERIODS.values()]
            + [(*tr, ("mcmc",), {"vote": v}) for v in REP["votes"]]
            + [(*tr, ("mcmc",), {"W": w}) for w in REP["sizes"]]
            + [(*va, ("mcmc",), {k: v}) for k, vals in REP["execution"].items() for v in vals]
            + [(*va, ("mcmc",), {"delta": v, "slip": REP["execution_slip"]}) for v in REP["execution"]["delta"]]
            + [(*y, BOOKS, {"slip": t}) for y in (va, oos) for t in TICKS]
            + [(*oos, ("mcmc",), {"stop": REP["stop"]}), (*SIZING, ("mcmc",), {}),
               (*SIZING, ("mcmc",), {"size": "risk", "risk": RISK_10X})])


def book(years, m, **settings):
    """One book at report.lev."""
    return runs.at_lev(runs.books(*years, (m,), **settings)[m], LEV)


# ---------------------------------------------------------------------------------- part C: the books (slides 6-11)
def results():
    """One row per period and book: trades, Sharpe with its 90% block-bootstrap interval, return, drawdown, HAC t."""
    out = []
    for period, years in PERIODS.items():
        for m in BOOKS:
            b = book(years, m)
            lo, hi = E.sharpe_ci(runs.returns(b["daily"]), **BOOT)
            out.append({"period": period, "years": f"{years[0]}-{years[1]}", "book": NAME[m], **runs.rows(b),
                        "sharpe_lo": lo, "sharpe_hi": hi})
    cols = ["period", "years", "book", "trades", "sharpe", "sharpe_lo", "sharpe_hi", "ret_yr", "max_dd", "hac_t",
            "win", "bp_trade", "avg_gross", "peak_margin", "calls", "final"]
    return pd.DataFrame(out)[cols]


def differences():
    """Each MLE book minus MCMC: Sharpe difference with two 90% intervals, per period: lo, hi with each book
    block-bootstrapped on its own (slide 13), paired_lo, paired_hi with the same blocks for both books."""
    out = []
    for period, years in PERIODS.items():
        r = {m: runs.returns(book(years, m)["daily"]) for m in BOOKS}
        for m in ("mle", "mle0"):
            d, lo, hi = E.sharpe_difference(r[m], r["mcmc"], **BOOT)
            _, plo, phi = E.paired_sharpe(r[m], r["mcmc"], **BOOT)
            out.append({"period": period, "difference": f"{NAME[m]} - MCMC", "sharpe_diff": d, "lo": lo, "hi": hi,
                        "paired_lo": plo, "paired_hi": phi})
    return pd.DataFrame(out)


def by_year(years, m, **settings):
    """The book by calendar year (trades counted in the year they close), plus the average win and loss in bp of the
    trade's notional and the break-even win rate |loss| / (win + |loss|)."""
    b = book(years, m, **settings)
    T = b["trades"].assign(year=lambda t: t.exit.dt.year.astype(str))
    Y = E.yearly(b["daily"], T, runs.returns(b["daily"]))
    Y.index = Y.index.astype(str)
    wl = {}
    for yr, g in [*T.groupby("year"), ("all", T)]:
        w, lo = g[g.pnl > 0].bp.mean(), g[g.pnl <= 0].bp.mean()
        wl[yr] = {"avg_win_bp": w, "avg_loss_bp": lo, "breakeven_win": -lo / (w - lo)}
    return Y.join(pd.DataFrame(wl).T)


def equity(years, books=("mcmc", "mle")):
    """{book: daily equity of $1M} at report.lev."""
    return {m: book(years, m)["daily"].equity for m in books}


# ------------------------------------------------------------------------------- part D: how the settings were chosen
def sweeps():
    """The MCMC book on 2000-10 (training data only) at each vote and each size per trade, at the 10x cap."""
    tr = PERIODS["train"]
    V = pd.DataFrame([{"vote": v, **runs.rows(runs.books(*tr, ("mcmc",), vote=v)["mcmc"])} for v in REP["votes"]])
    S = pd.DataFrame([{"W": w, **runs.rows(runs.books(*tr, ("mcmc",), W=w)["mcmc"])} for w in REP["sizes"]])
    return V, S


def execution():
    """The MCMC book on 2011-17 (validation) with one execution setting changed at a time: the fill rule (keep), the
    slippage allowance in the band (delta, ticks) and a cap on the sessions in a trade (cap; the rule has none).
    Each table includes the rule's own value (ours = True).  The allowance only pays off when fills slip, so its sweep
    is repeated with report.execution_slip ticks of slippage charged."""
    va, flies = PERIODS["validation"], config()["flies"]["rule"]
    rows = []
    for k, vals in REP["execution"].items():
        for v in sorted(set(vals) | ({flies[k]} if flies[k] is not None else set()), key=float) + (
                [None] if flies[k] is None else []):
            st = {} if v == flies[k] else {k: v}
            rows.append({"setting": k, "value": "none" if v is None else v, "ours": v == flies[k],
                         **runs.rows(runs.books(*va, ("mcmc",), **st)["mcmc"])})
    slip = REP["execution_slip"]
    for v in sorted(set(REP["execution"]["delta"]) | {flies["delta"]}):
        st = {"slip": slip} | ({} if v == flies["delta"] else {"delta": v})
        rows.append({"setting": f"delta, +{slip:g} tick charged", "value": v, "ours": v == flies["delta"],
                     **runs.rows(runs.books(*va, ("mcmc",), **st)["mcmc"])})
    return pd.DataFrame(rows)


def best(D, by):
    """The row with the highest Sharpe for each value of `by` (a column), or of the whole table if by is None."""
    return D.loc[D.groupby(by).sharpe.idxmax()] if by else D.loc[[D.sharpe.idxmax()]]


# ---------------------------------------------------------------------------------- part E: costs (slide 12)
def same_signals(base, other):
    """True if every trade of `other` that `base` also made (same fly, signal day, side) has the same entry, exit, mu,
    vote and half-life: extra slippage is charged on fills only and never changes a decision."""
    j = base.merge(other, on=["fly", "signal", "side"], suffixes=("_0", "_1"))
    for c in ("entry", "exit", "mu", "vote", "hl"):
        a, b = j[c + "_0"], j[c + "_1"]
        same = np.isclose(a, b, rtol=0, atol=1e-9) if pd.api.types.is_float_dtype(a) else a == b
        if not same.all():
            return False
    return True


def costs():
    """Validation and out of sample at +0..+3 ticks of extra slippage per contract per side: Bertram's band keeps its
    cost, so only the fills get worse.  One row per period, book and tick level, with the break-even tick level."""
    out = []
    for period in ("validation", "oos"):
        years = PERIODS[period]
        for m in BOOKS:
            base = runs.books(*years, (m,))[m]["trades"]
            rows = []
            for t in TICKS:
                b = book(years, m, slip=t)
                assert same_signals(base, b["trades"]), f"{period} {m} +{t:g} tick changed a signal"
                r = runs.rows(b)
                rows.append({"period": period, "book": NAME[m], "ticks": t, "trades": r["trades"],
                             "ret_yr": r["ret_yr"], "sharpe": r["sharpe"], "max_dd": r["max_dd"], "hac_t": r["hac_t"]})
            be, extrapolated = E.break_even([r["ticks"] for r in rows], [r["sharpe"] for r in rows])
            out += [{**r, "break_even_ticks": be, "extrapolated": extrapolated} for r in rows]
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------ part F: the drawdowns (slide 10)
def drawdowns(m="mcmc", floor=15e3):
    """The two drawdowns of slide 10, one per window of report.drawdowns: each market's P&L from the window's highest
    close to its low (the daily position log, exact), markets that lost more than `floor` dollars shown alone.  depth:
    the drawdown at the low, from the book's highest close so far."""
    b = book(PERIODS["oos"], m)
    eq, P = b["daily"].equity, b["positions"]
    out = []
    for n, (lo, hi) in enumerate(REP["drawdowns"], 1):
        start, tr, depth = E.drawdown_in(eq, lo, hi)
        w = P[(P.date > start) & (P.date <= tr)]
        by = w.groupby(w.fly.str.split("[").str[0]).pnl.sum().sort_values()
        total, big = by.sum(), by[by < -floor]
        rows = [{"market": f"{MARKET[t]} ({t})", "sector": SECTOR[t], "pnl": v} for t, v in big.items()]
        rows += [{"market": "All other markets", "sector": "", "pnl": by.drop(big.index).sum()},
                 {"market": "Whole drawdown", "sector": "", "pnl": total}]
        out.append(pd.DataFrame(rows).assign(drawdown=n, start=start.date(), trough=tr.date(), depth=depth,
                                             share=lambda d, total=total: d.pnl / total))
    return pd.concat(out, ignore_index=True)


# -------------------------------------------------------------------- part G: the trades, 2001-17 (slides 17-20)
def trade_list(b, period):
    """One row per trade: market, dates, size, and $ P&L before and after costs.  Costs are paid half at the fill and
    half at the exit; the fill day's only entry in the position log is that first half, so the round trip is twice it."""
    T, P = b["trades"], b["positions"]
    half = P[P.date == P.entry].groupby(["fly", "entry"]).pnl.sum()
    cost = -2 * half.reindex(pd.MultiIndex.from_arrays([T.fly, T.entry])).to_numpy()
    market = T.fly.str.split("[").str[0]
    return pd.DataFrame({
        "period": period, "market": market, "sector": market.map(SECTOR), "fly": T.fly,
        "side": np.where(T.side > 0, "long", "short"), "signal_date": T.signal.dt.date, "entry_date": T.entry.dt.date,
        "exit_date": T.exit.dt.date, "sessions_held": T.hold, "exit_reason": T.why, "lots": T.lots,
        "notional_usd": T.notional.round(2), "pnl_before_costs_usd": (T.pnl + cost).round(2), "costs_usd": cost.round(2),
        "pnl_usd": T.pnl.round(2), "return_bp": T.bp.round(3), "vote": T.vote, "half_life_sessions": T.hl.round(2)})


def trades(books=("mcmc", "mle0")):
    """{book: every trade of the 10x books on 2000-10 and 2011-17 that closed in 2001-17} (the appendix slides)."""
    out = {}
    for m in books:
        L = [trade_list(runs.books(*PERIODS[p], (m,))[m], p) for p in ("train", "validation")]
        T = pd.concat(L, ignore_index=True)
        out[m] = T[pd.to_datetime(T.exit_date).dt.year >= 2001]
    return out


def appendix(T, top=5):
    """The appendix numbers from trades(): per book, per exit reason (MCMC), per exit year and per market."""
    book = []
    for m, t in T.items():
        w, lo = t[t.pnl_usd > 0], t[t.pnl_usd <= 0]
        book.append({"book": NAME[m], "trades": len(t), "win_rate": len(w) / len(t), "avg_win_bp": w.return_bp.mean(),
                     "avg_loss_bp": lo.return_bp.mean(), "avg_bp": t.return_bp.mean(), "usd_per_trade": t.pnl_usd.mean(),
                     "profit_factor": w.pnl_usd.sum() / -lo.pnl_usd.sum(), "pnl_usd": t.pnl_usd.sum(),
                     "worst_trade_usd": t.pnl_usd.min(), "worst_in_avg_wins": -t.pnl_usd.min() / w.pnl_usd.mean(),
                     "held_win": w.sessions_held.mean(), "held_loss": lo.sessions_held.mean()})
    mc = T["mcmc"]
    exits = mc.groupby("exit_reason").agg(trades=("pnl_usd", "size"), usd_per_trade=("pnl_usd", "mean"),
                                          sessions_held=("sessions_held", "mean")).reset_index()
    year = pd.DataFrame({NAME[m]: t.groupby(pd.to_datetime(t.exit_date).dt.year).pnl_usd.sum() for m, t in T.items()})
    val = pd.DataFrame([{"book": NAME[m], "trades": (v := t[t.period == "validation"]).shape[0],
                         "pnl_usd": v.pnl_usd.sum(), "avg_bp": v.return_bp.mean()} for m, t in T.items()])
    mk = pd.DataFrame({NAME[m]: t.groupby("market").pnl_usd.sum() for m, t in T.items()}).fillna(0.0)
    lead = mk[NAME["mcmc"]].sort_values(ascending=False).index[:top]
    market = pd.concat([mk.loc[lead], mk.drop(lead).sum().to_frame("Other markets").T])
    return pd.DataFrame(book), exits, year.rename_axis("exit_year"), val, market.rename_axis("market")


# ------------------------------------------------------------- part H: exploratory, stop loss and sizing (slide 15)
def exploratory():
    """Two attempts to cut the drawdowns, neither in the frozen rule: a stop loss on 2018-25, and equal-risk sizing on
    2023-24 (the cocoa drawdown).  Each next to the same run without it; MCMC book."""
    oos = PERIODS["oos"]
    rows = [{"test": "stop loss", "years": "2018-25", "variant": v, **runs.rows(book(oos, "mcmc", **s))}
            for v, s in (("frozen rule", {}), (f"stop {REP['stop']:g}x the distance to mu", {"stop": REP["stop"]}))]
    rows += [{"test": "equal-risk sizing", "years": f"{SIZING[0]}-{SIZING[1]}", "variant": v,
              **runs.rows(book(SIZING, "mcmc", **s))}
             for v, s in (("frozen rule", {}), ("equal-risk sizing", {"size": "risk", "risk": RISK_10X}))]
    return pd.DataFrame(rows), by_year(SIZING, "mcmc", size="risk", risk=RISK_10X)
