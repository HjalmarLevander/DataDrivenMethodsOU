"""Backtest engine (crack spreads, parts A-B) and performance statistics (all parts)."""
import numpy as np
import pandas as pd


def backtest(x, fits, c, hold=20, stop=4.0, start=0):
    """Trade one spread series with one position at a time.

    fits: {anchor index: (centre, entry band, scale, exit target, gate or None)}; the fit with the
    latest anchor <= i is used at close i. A signal at close i fills at close i+1. Exits (target,
    stop, timeout) are frozen at entry and also fill next close; no new entry on an exit's fill day.
    Returns daily P&L, net P&L per trade, and the index of the last exit fill.
    """
    anchors = np.array(sorted(fits))
    pnl, trades = np.zeros(len(x)), []
    i, pos, last = max(anchors[0], start), None, -1
    while i < len(x) - 2:
        if pos is None:
            if i > anchors[-1] + 4:
                break
            centre, band, scale, target, gate = fits[anchors[anchors <= i][-1]]
            dev = x[i] - centre
            side = -np.sign(dev)
            if band <= abs(dev) < stop * scale and (gate is None or gate(x[i], side)):
                pos = {"q": side, "centre": centre, "target": target, "scale": scale, "fill": i + 1}
                pnl[i + 1] -= c / 2
        else:
            pnl[i + 1] += pos["q"] * (x[i + 1] - x[i])
            dev = x[i] - pos["centre"]
            if (pos["q"] * dev >= pos["target"] or -pos["q"] * dev >= stop * pos["scale"]
                    or i - pos["fill"] >= hold - 1):
                pnl[i + 1] -= c / 2
                trades.append(pos["q"] * (x[i + 1] - x[pos["fill"]]) - c)
                pos, last = None, i + 1
                i += 1  # skip the exit's fill day
        i += 1
    return pnl, np.array(trades), last


def stats(pnl, trades):
    """Annualised Sharpe and Sortino of daily P&L (flat days included), max drawdown, trade stats.  A policy that
    never trades has flat P&L: its Sharpe and Sortino are NaN."""
    equity = np.cumsum(pnl)
    downside = np.sqrt(np.mean(np.minimum(pnl, 0) ** 2))
    with np.errstate(invalid="ignore", divide="ignore"):     # 0 / 0 for a policy that never trades
        sharpe = np.sqrt(252) * pnl.mean() / pnl.std(ddof=1)
        sortino = np.sqrt(252) * pnl.mean() / downside
    return {"total": pnl.sum(), "sharpe": sharpe, "sortino": sortino,
            "max_dd": np.max(np.maximum.accumulate(equity) - equity),
            "trades": len(trades),
            "mean_net": trades.mean() if len(trades) else np.nan}


# ---------------------------------------------------------------- the butterfly book (futures/engine.py)
def annual_return(r):
    """Compound return per year of daily returns r (the total return if r covers less than a year)."""
    n = len(r) / 252
    g = float(np.prod(1 + np.asarray(r, float)))
    return g ** (1 / n) - 1 if n >= 1 else g - 1


def sharpe(r):
    return r.mean() / r.std() * np.sqrt(252)


def t_stat(r):
    """Plain t of the mean daily return: mean / (sd / sqrt(n)), i.e. Sharpe x sqrt(years)."""
    return float(r.mean() / r.std() * np.sqrt(len(r)))


def _hac(x, lags=21):
    """t of the mean of x with Newey-West (Bartlett) standard errors."""
    x = np.asarray(x, float)
    e = x - x.mean()
    n = len(x)
    v = e @ e / n + 2 * sum((1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n for k in range(1, lags + 1))
    return float(x.mean() / np.sqrt(v / n))


def _block_sharpes(r, block, n, seed):
    """Annualised Sharpe ratios of n resamples of the daily returns r, each made of 21-day blocks (moving block
    bootstrap, so the autocorrelation of overlapping trades is kept)."""
    x = np.asarray(r, float)
    st = np.random.default_rng(seed).integers(0, len(x) - block, (n, len(x) // block))
    a = x[(st[:, :, None] + np.arange(block)).reshape(n, -1)]
    return a.mean(1) / a.std(1) * np.sqrt(252)


def sharpe_ci(r, block=21, n=2000, seed=0):
    """90% interval of the annualised Sharpe ratio of daily returns r (moving block bootstrap)."""
    s = _block_sharpes(r, block, n, seed)
    return float(np.quantile(s, .05)), float(np.quantile(s, .95))


def sharpe_difference(x, y, block=21, n=2000, seed=0):
    """Sharpe(x) - Sharpe(y) with a 90% interval, each book resampled on its own (slide 13): y with the resamples of
    its own sharpe_ci (`seed`), x with `seed + 1`."""
    d = _block_sharpes(x, block, n, seed + 1) - _block_sharpes(y, block, n, seed)
    return float(sharpe(x) - sharpe(y)), float(np.quantile(d, .05)), float(np.quantile(d, .95))


def paired_sharpe(x, y, block=21, n=2000, seed=0):
    """Sharpe(x) - Sharpe(y) on common days, with a 90% interval from resampling the same 21-day blocks of both books
    (paired: it keeps the correlation between the two books)."""
    i = x.index.intersection(y.index)
    X = np.c_[x.reindex(i), y.reindex(i)]
    st = np.random.default_rng(seed).integers(0, len(X) - block, (n, len(X) // block))
    sr = lambda a: a.mean(0) / a.std(0) * np.sqrt(252)
    bs = np.array([np.subtract(*sr(X[j])) for j in (st[:, :, None] + np.arange(block)).reshape(n, -1)])
    return float(np.subtract(*sr(X))), float(np.quantile(bs, .05)), float(np.quantile(bs, .95))


def book_summary(L, T, r, calls=()):
    """One row per book: trades, Sharpe, return per year, max drawdown, leverage, margin use, plain and HAC t."""
    eq = L.equity
    start = eq.iloc[0] / (1 + r.iloc[0])                          # equity at the close before the first day
    return {"trades": len(T), "sharpe": sharpe(r), "ret_yr": annual_return(r),
            "max_dd": -(eq / np.maximum(eq.cummax(), start) - 1).min(),
                "avg_gross": (L.gross / eq).mean(), "peak_gross": (L.gross / eq).max(), "peak_margin": (L.maint / eq).max(),
                "calls": len(calls), "t": t_stat(r), "hac_t": _hac(r.to_numpy()), "bp_trade": T.bp.mean() if len(T) else np.nan,
                "win": (T.pnl > 0).mean() if len(T) else np.nan}


def yearly(L, T, r):
    """One row per calendar year, plus "all": trades (by exit), return, Sharpe, Sortino, max drawdown, Calmar, t, HAC t, win.
    Sortino: mean / root-mean-square of the negative daily returns.  Calmar: return per year / max drawdown."""
    def row(rr, eq, t):
        ret = annual_return(rr)
        start = eq.iloc[0] / (1 + rr.iloc[0])                 # equity at the close before the first day
        dd = -(eq / np.maximum(eq.cummax(), start) - 1).min()
        down = np.sqrt(np.mean(np.minimum(rr, 0) ** 2))
        return {"trades": len(t), "return": ret, "sharpe": sharpe(rr), "sortino": rr.mean() / down * np.sqrt(252),
                "max_dd": dd, "calmar": ret / dd if dd > 0 else np.nan, "t": t_stat(rr), "hac_t": _hac(rr.to_numpy()),
                "win": (t.pnl > 0).mean() if len(t) else np.nan}
    yr = pd.to_datetime(T.exit).dt.year if len(T) else pd.Series(dtype=int)
    rows = {y: row(r[r.index.year == y], L.equity[L.index.year == y], T[yr == y]) for y in sorted(set(r.index.year))}
    rows["all"] = row(r, L.equity, T)
    return pd.DataFrame(rows).T.rename_axis("year")


def risk_report(L, T, calls=(), model="none"):
    """Drawdown, worst day, worst single trade, margin use, and the leverage at which this path would have failed.
    Return per $ of notional r_t = P&L_t / max(gross_(t-1), gross_t) is leverage-free; d* = its worst drawdown (summed).
    At a constant leverage L equity falls ~ L d*: wiped out at L = 1/d*, margin-called (maintenance m) at 1/(d* + m)."""
    import pandas as pd
    eq, lev = L.equity, L.gross / L.equity
    r = eq.pct_change().fillna(eq.iloc[0] / 1e6 - 1)
    dd = eq / eq.cummax() - 1
    trough = dd.idxmin()
    peak = eq[:trough].idxmax()
    rec = eq[trough:][eq[trough:] >= eq[peak]]
    print(f"max drawdown   {-dd.min():6.1%}   peak {peak:%Y-%m-%d} -> trough {trough:%Y-%m-%d} -> "
          + (f"recovered {rec.index[0]:%Y-%m-%d}" if len(rec) else "not recovered"))
    print(f"worst day      {r.min():+6.2%}   {r.idxmin():%Y-%m-%d}")
    print(f"peak leverage  {lev.max():6.1f}x  {lev.idxmax():%Y-%m-%d}  (average {lev.mean():.1f}x)")
    g0 = np.maximum(L.gross.shift().fillna(0), L.gross)                 # a day that opens from flat: today's notional
    rn = (L.pnl / g0).where(g0 > 0, 0.0)
    u = rn.cumsum()
    dstar = -(u - u.cummax()).min()
    print(f"per $ notional worst drawdown d* = {dstar:.2%} (trough {(u - u.cummax()).idxmin():%Y-%m-%d}), worst day {rn.min():+.2%}")
    print("breaking leverage (gross / equity) on this path:   " + "   ".join(
        f"{'wiped out' if m == 0 else f'margin {m:.0%}'}: {1 / (dstar + m):.0f}x" for m in (0, .02, .05, .10)))
    if len(T):
        print("worst single trades (deepest open loss, % of equity):" + "".join(
            f"\n               {x.fly:22s} {x.worst:+6.2%}  "
            f"{'never below 0' if pd.isna(x.worst_day) else f'{pd.Timestamp(x.worst_day):%Y-%m-%d}':>13s}  closed {x.pnl:+10,.0f} ({x.why})"
            for x in T.nsmallest(3, "worst").itertuples()))
    if model != "none":
        m = L.maint / L.equity
        print(f"margin ({model}): used peak {m.max():.2%} of equity ({m.idxmax():%Y-%m-%d}), average {m.mean():.2%}, "
              f"days above 50% / 80%: {(m > .5).sum()} / {(m > .8).sum()}")
        print(f"margin calls   {len(calls)}" + "".join(f"\n               {pd.Timestamp(d):%Y-%m-%d}  cut {c:.1%}" for d, _, c in calls[:10]))


def significance(r, T):
    """Book: plain and HAC t of the mean daily return; trades: t of the mean P&L per trade (bp) and the win rate."""
    print(f"t-stats        daily mean return: t {t_stat(r):.2f} plain, {_hac(r.to_numpy()):.2f} HAC(21)", end="")
    if len(T):
        b, w = T.bp.dropna(), (T.pnl > 0).mean()
        print(f" | per trade {b.mean():.1f} bp, t {b.mean() / b.std() * np.sqrt(len(b)):.2f}, win {w:.0%} "
              f"(z {(w - .5) / np.sqrt(.25 / len(T)):.1f} vs 50%)")
    else:
        print()


def break_even(ticks, sr):
    """(ticks at which Sharpe = 0, extrapolated?) by linear interpolation; beyond the last level, from the last two."""
    t, s = np.asarray(ticks, float), np.asarray(sr, float)
    for i in range(1, len(t)):
        if s[i - 1] > 0 >= s[i]:
            return t[i - 1] + s[i - 1] / (s[i - 1] - s[i]) * (t[i] - t[i - 1]), False
    if s[-1] > 0 and s[-1] < s[-2]:
        return t[-1] + s[-1] / (s[-2] - s[-1]) * (t[-1] - t[-2]), True
    return (np.nan, False) if s[0] > 0 else (0.0, False)


def drawdown_in(eq, lo, hi):
    """A drawdown inside the window lo..hi (slide 10): (start, low, depth).  low: the day in the window furthest below
    the book's highest close so far; start: the highest close in the window before it; depth: the drawdown at the low,
    measured from the book's highest close so far."""
    dd = eq / eq.cummax() - 1
    low = dd[lo:hi].idxmin()
    return eq[lo:low].idxmax(), low, float(dd[low])
