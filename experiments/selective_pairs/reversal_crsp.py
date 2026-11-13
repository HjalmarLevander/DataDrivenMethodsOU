"""EXPLORATORY (not pre-registered; design fixed before running): the many-stock version of the same idea. Industry-relative
5-day reversal on point-in-time S&P 500 stocks, CRSP development period 2003-2012 only.

Every 5 sessions, at the close of day t: each stock's 5-session return minus its GICS industry group's mean; weights
-(dev) / sum |dev| (dollar-neutral, gross 1), optionally divided by the stock's 60-session volatility first ("vol-scaled", after
Blitz et al.). Positions are set at the close of t + 1 (one-day wait, against bid-ask bounce) and held 5 sessions. Costs: half the
CRSP closing quoted spread on every dollar traded, at the trade date. Output: out/reversal_crsp.json
"""
import json

import numpy as np
import pandas as pd

from run_crsp import load, point_in_time

R, P, Q, mem, gics = load()
R, P, Q = R.loc["2002-06-01":], P.loc["2002-06-01":], Q.loc["2002-06-01":]
vix = pd.read_csv("../eda_etf_pairs/data/close.csv", index_col=0, parse_dates=True)["^VIX"].reindex(R.index).ffill()
dates = R.index
vol60 = R.rolling(60, min_periods=40).std()
q_fill = Q.T.fillna(Q.median(1)).T.fillna(0.001)           # a missing quote: that day's cross-sectional median spread
logret = np.log1p(R.fillna(0))
r5 = logret.rolling(5).sum()
out = {}
for scaled in (False, True):
    w_prev = pd.Series(dtype=float)
    net, gross, vix_at = [], [], []
    cache = {}
    t = np.searchsorted(dates, pd.Timestamp("2003-01-02"))
    while t + 6 < len(dates):
        day = dates[t]
        key = (day.year, day.month)
        if key not in cache:
            cache[key] = point_in_time(mem, gics, day)
        g = cache[key]
        ok = [c for c in g.index if c in R.columns and np.isfinite(r5.at[day, c]) and P.at[day, c] >= 5 and np.isfinite(vol60.at[day, c])]
        x = r5.loc[day, ok]
        dev = x - x.groupby(g.reindex(ok).values).transform("mean")
        if scaled:
            dev = dev / vol60.loc[day, ok]
        w = -(dev / dev.abs().sum())
        trade_day = dates[t + 1]
        turnover = w.subtract(w_prev, fill_value=0).abs()
        cost = float((turnover * q_fill.loc[trade_day, turnover.index] / 2).sum())
        hold = R.iloc[t + 2:t + 7][w.index].fillna(0)        # returns earned from the close of t+1 to the close of t+6
        r = hold.values @ w.values
        r[0] -= cost
        net += list(r)
        gross += list(hold.values @ w.values)
        vix_at += [vix.iloc[t]] * len(r)
        w_prev = w
        t += 5
    n, gr, v = np.array(net), np.array(gross), np.array(vix_at)
    sh = lambda a: a.mean() / a.std() * np.sqrt(252)
    years = pd.Series(n, index=dates[np.searchsorted(dates, pd.Timestamp("2003-01-02")) + 2:][:len(n)])
    res = dict(net_sharpe=sh(n), gross_sharpe=sh(gr), net_pct_per_year=100 * n.mean() * 252, gross_pct_per_year=100 * gr.mean() * 252,
               vol_pct=100 * n.std() * np.sqrt(252), by_year=(years.groupby(years.index.year).sum() * 100).round(2).to_dict(),
               by_vix={lab: dict(days=int(m.sum()), net_sharpe=sh(n[m]), net_pct_per_year=100 * n[m].mean() * 252)
                       for lab, m in (("VIX < 20", v < 20), ("VIX 20-30", (v >= 20) & (v < 30)), ("VIX > 30", v >= 30))},
               gated_vix20=dict(net_sharpe=sh(np.where(v > 20, n, 0)), net_pct_per_year=100 * np.where(v > 20, n, 0).mean() * 252))
    out["vol-scaled" if scaled else "plain"] = res
    print("vol-scaled" if scaled else "plain", json.dumps({k: (round(val, 3) if isinstance(val, float) else val) for k, val in res.items()}, default=float)[:900])
json.dump(out, open("out/reversal_crsp.json", "w"), default=float, indent=1)
