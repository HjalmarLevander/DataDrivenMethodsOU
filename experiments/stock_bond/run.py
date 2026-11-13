"""Stocks against bonds: is the "they move oppositely" intuition a tradable mean-reverting spread?

Design fixed before running. Daily closes 2003-2026, dividend-adjusted, all funds still listed (no survivorship question).
 A  Is the negative correlation stable? Rolling 252-session correlation of daily returns, by period, with its range.
 B  Does the spread revert? Walk-forward per calendar year: beta from the previous 504 sessions (OLS on log prices) frozen, then
    out of sample the 5-session reversion slope against a shuffled-increment random-walk control, the variance ratio, and the
    moving-centre MCMC's permanent share w. Stock-bond pairs plus same-direction controls (SPY/QQQ, SPY/EFA, TLT/IEF).
 C  Trade it: the z-rule (enter 1.5 sd, exit at the centre, 20-session cap, 4-sd stop) with next-close fills and stated costs.
 D  Cross-asset reversal: after stocks beat bonds over k sessions, do they lose over the next k? k = 1, 5, 20, 60.
 E  Where the insight does pay: a volatility-balanced long-stock + long-bond portfolio against the same pair traded as a spread.
Run: PYTHONPATH=../../src caffeinate -i ../../.venv/bin/python run.py    Output: out/*.csv, out/summary.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from pairbook_shim import trade_pair
from project.online import LOG2, PathMCMC

FORM, FWD = 504, 5
C = pd.read_csv("data/close.csv", index_col=0, parse_dates=True)
R = C.pct_change(fill_method=None)
BP = dict(SPY=1, QQQ=1, IWM=1, EFA=1, TLT=2, IEF=2, SHY=2, LQD=3, AGG=3, TIP=3, HYG=3, GLD=1, DBC=8)
PAIRS = [("SPY", "TLT", "stock-bond"), ("SPY", "IEF", "stock-bond"), ("SPY", "LQD", "stock-bond"), ("SPY", "AGG", "stock-bond"),
         ("QQQ", "TLT", "stock-bond"), ("IWM", "TLT", "stock-bond"), ("EFA", "TLT", "stock-bond"), ("SPY", "HYG", "stock-credit"),
         ("SPY", "GLD", "stock-gold"), ("SPY", "QQQ", "same direction"), ("SPY", "EFA", "same direction"), ("TLT", "IEF", "same direction")]
sh = lambda r: np.mean(r) / np.std(r) * np.sqrt(252) if np.std(r) > 0 else np.nan
Path("out").mkdir(exist_ok=True)
out = {}

# A -----------------------------------------------------------------------------------------------------------------------
rows = []
for y, x, _ in PAIRS:
    if x in ("QQQ", "EFA", "IEF"):
        continue
    c = R[y].rolling(252).corr(R[x]).dropna()
    rows.append(dict(pair=f"{y}/{x}", full=c.mean(), min=c.min(), max=c.max(),
                     **{p: c[str(a):str(b)].mean() for p, (a, b) in
                        {"2003-07": (2003, 2007), "2008-12": (2008, 2012), "2013-19": (2013, 2019),
                         "2020-21": (2020, 2021), "2022-23": (2022, 2023), "2024-26": (2024, 2026)}.items()},
                     share_positive=float((c > 0).mean())))
A = pd.DataFrame(rows)
A.round(3).to_csv("out/A_correlation.csv", index=False)
out["A"] = A.round(4).to_dict("records")
print("A. rolling 252-session return correlation\n", A.round(2).to_string(index=False))

# B, C --------------------------------------------------------------------------------------------------------------------
def slope(st, sd):
    z, f = (st - st.mean()) / sd, (st[FWD:] - st[:-FWD]) / sd
    return np.polyfit(z[:-FWD], f, 1)[0]


def one(y, x, kind, Y, seed):
    d = np.log(C[[y, x]]).dropna()
    rr = R[[y, x]].reindex(d.index)
    test = np.flatnonzero(d.index.year == Y)
    if len(test) < 120 or test[0] < FORM:
        return None
    i0, i1 = test[0], test[-1] + 1
    F = d.iloc[i0 - FORM:i0]
    beta = np.polyfit(F[x].values, F[y].values, 1)[0]
    s = (d[y] - beta * d[x]).values[i0 - FORM:i1]
    sf, st = s[:FORM], s[FORM:]
    sd = sf.std()
    rng = np.random.default_rng(seed)
    dd = np.diff(st)
    null = [slope(np.r_[st[0], st[0] + np.cumsum(rng.permutation(dd))], sd) for _ in range(40)]
    th = PathMCMC(chains=16, rng=rng).run(sf, iters=3000, warmup=1500, thin=5).reshape(-1, 3)
    h, s_, q = th.T
    w = q / (s_ ** 2 * -np.expm1(-2 * LOG2 / h) + q)
    vr = lambda k: np.var(st[k:] - st[:-k]) / (k * np.var(dd))
    m = pd.Series(s).rolling(60).mean().values
    rs = pd.Series(s).rolling(60).std().values
    n = i1 - i0
    c = (BP[y] + abs(beta) * BP[x]) * 1e-4
    net, gross, trades = trade_pair(s, rr[y].values[i0:i1], rr[x].values[i0:i1], beta, np.full(n, BP[y] * 1e-4),
                                    np.full(n, BP[x] * 1e-4), FORM, m, 1.5 * rs, 4.0 * rs, news=False)
    return dict(pair=f"{y}/{x}", kind=kind, year=Y, beta=beta, cost_over_sd=c / sd, slope=slope(st, sd), null=np.mean(null),
                vr5=vr(5), vr20=vr(20), w=np.median(w), hl=np.median(h), net=np.sum(net), gross=np.sum(gross),
                trades=len(trades), sd=sd)


jobs = [(y, x, k, Y, 7000 + i * 100 + Y) for i, (y, x, k) in enumerate(PAIRS) for Y in range(2005, 2027)]
res = [r for r in Parallel(n_jobs=8)(delayed(one)(*j) for j in jobs) if r is not None]
B = pd.DataFrame(res)
B.to_csv("out/B_pair_years.csv", index=False)
B["excess"] = B.slope - B.null
P = B.groupby(["pair", "kind"], sort=False).agg(
    years=("year", "size"), beta=("beta", "median"), cost_over_sd=("cost_over_sd", "median"), slope=("slope", "mean"),
    null=("null", "mean"), excess=("excess", "mean"), excess_t=("excess", lambda v: v.mean() / v.std() * np.sqrt(len(v))),
    vr5=("vr5", "median"), vr20=("vr20", "median"), w=("w", "median"), hl=("hl", "median"),
    net_per_year=("net", "mean"), gross_per_year=("gross", "mean"), trades_per_year=("trades", "mean")).reset_index()
P.round(4).to_csv("out/B_by_pair.csv", index=False)
out["B"] = P.round(4).to_dict("records")
pd.set_option("display.width", 250)
print("\nB/C. walk-forward per pair (slope: negative = reverting; null = the same test on random walks)\n",
      P.round(3).to_string(index=False))

# D -----------------------------------------------------------------------------------------------------------------------
rows = []
for y, x in (("SPY", "TLT"), ("SPY", "IEF"), ("QQQ", "TLT")):
    d = np.log(C[[y, x]]).dropna()
    rel = (d[y] - d[x]).values                       # unhedged relative strength, stocks minus bonds
    for k in (1, 5, 20, 60):
        past = rel[k:-k] - rel[:-2 * k]
        fwd = rel[2 * k:] - rel[k:-k]
        b = np.polyfit(past, fwd, 1)[0]
        se = np.std(fwd - b * past) / (np.std(past) * np.sqrt(len(past) / k))      # overlap-adjusted
        rows.append(dict(pair=f"{y}-{x}", k=k, slope=b, t=b / se, corr=np.corrcoef(past, fwd)[0, 1]))
Dd = pd.DataFrame(rows)
Dd.round(4).to_csv("out/D_reversal.csv", index=False)
out["D"] = Dd.round(4).to_dict("records")
print("\nD. does stock-minus-bond relative strength over k sessions reverse over the next k?\n", Dd.round(3).to_string(index=False))

# E -----------------------------------------------------------------------------------------------------------------------
rows = []
for y, x in (("SPY", "TLT"), ("SPY", "IEF")):
    r = R[[y, x]].dropna()
    v = r.rolling(252).std().shift(1)                                       # causal volatility weights
    wgt = (1 / v).div((1 / v).sum(1), axis=0)
    both = (r * wgt).sum(1).loc[v.dropna().index]                           # long both, volatility balanced
    sprd = (r[y] * wgt[y] - r[x] * wgt[x]).loc[v.dropna().index]            # long stocks, short bonds
    rows.append(dict(pair=f"{y}+{x}", long_both_sharpe=sh(both), long_both_pct=100 * both.mean() * 252, long_both_vol=100 * both.std() * np.sqrt(252),
                     spread_sharpe=sh(sprd), spread_pct=100 * sprd.mean() * 252, spread_vol=100 * sprd.std() * np.sqrt(252),
                     stock_only_sharpe=sh(r[y]), stock_only_vol=100 * r[y].std() * np.sqrt(252)))
E = pd.DataFrame(rows)
E.round(3).to_csv("out/E_portfolio.csv", index=False)
out["E"] = E.round(4).to_dict("records")
print("\nE. what the negative correlation is actually worth: hold both, or trade the spread?\n", E.round(2).to_string(index=False))
json.dump(out, open("out/summary.json", "w"), default=float, indent=1)
