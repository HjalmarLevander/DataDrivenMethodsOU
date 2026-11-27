"""Where does the method actually work? A wide MCMC screen over S&P 500 same-industry stock pairs, DEVELOPMENT DATA ONLY (2001-2012).

Exploratory (Hjalmar, 2026-11-08), but the design is written down before running and the 2013-2017 validation years are not loaded.
The posterior screen said stock pairs are the right instrument (44% inside the design map against 3% for multi-asset ETF pairs) and
that the binding constraint is execution cost. So this widens the universe 5x and lets the posterior pick, at three cost levels.

Every January and July 2003-2012 (20 formations):
  candidates  point-in-time S&P 500 members with a point-in-time GICS industry group, price >= $5, complete 504-session formation
              returns; pairs within the same industry group; the 300 closest by Gatev distance (normalised index SSD).
  hedge ratio volatility-matched sd(ret_a)/sd(ret_b) from the formation window, frozen (the OLS log-level ratio is unusable).
  posterior   project.online.PathMCMC on the 504-session formation spread -> median half-life and permanent share w.
  books       IN-REGION  half-life <= 20 and w <= 0.15   |   CLOSEST-60  the earlier book (distance only)   |   ALL-300
  rules       z-rule (enter 1.5 sd, exit at the centre, 20-session cap, 4-sd stop) and the Bertram band, next-close fills.
  costs       the real CRSP closing quoted spread of each leg per round trip, charged at 100% / 50% / 25%, to bracket crossing the
              spread against posting inside it. ("crossing" = you pay the half-spread on each leg at entry and again at exit.)
Every TRADE is also recorded with the non-price state at its entry, so that "when does it work" can be tested rather than assumed:
  spread_shock  each leg's quoted spread divided by its trailing 60-session median. A liquidity shock, not news (Engelberg, Gao &
                Jagannathan: liquidity-driven divergences converge, news-driven ones do not).
  volume_spike  each leg's dollar volume divided by its trailing 60-session median. Information arrives with volume, so a spike
                suggests permanent repricing -- an observable proxy for the w the posterior infers.
  size          the smaller leg's market cap. Smaller, less liquid pairs reconverge faster but cost more.
  vol_regime    the spread's trailing 20-session volatility divided by its trailing 252-session volatility.
  depth         |z| at entry.
Output: out/pairs.csv, out/trades.csv (trade level with entry features), out/daily.csv.gz
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path("../selective_pairs").resolve()))
from pairbook import FORM, TRADE, ssd_top
from project.online import LOG2, PathMCMC
from pairbook import trade_pair
from project.simtrade import Band, trade
from run_crsp import CUT, RAW, load, point_in_time


def load_extra():
    """load() plus dollar volume and market capitalisation, which the base loader drops."""
    R, P, Q, mem, gics = load()
    d = pd.read_parquet(RAW / "daily.parquet", columns=["permno", "date", "prc", "vol", "shrout"])
    d = d[d.date <= CUT]
    d["prc"] = d.prc.abs()
    d["dv"] = d.prc * d.vol
    d["cap"] = d.prc * d.shrout
    DV, CAP = (d.pivot(index="date", columns="permno", values=v).astype(float) for v in ("dv", "cap"))
    for M in (DV, CAP):
        M.index = pd.to_datetime(M.index)
    return R, P, Q, mem, gics, DV.reindex(R.index), CAP.reindex(R.index)

K, FWD = 300, 5
BAND = Band(1.0)
COSTS = {"crossing": 1.0, "half": 0.5, "quarter": 0.25}


def one(key, s, ra, rb, beta, qa, qb, feat, seed):
    """Posterior on the formation spread, then both rules at each cost level."""
    sf = s[:FORM]
    sd = sf.std()
    rng = np.random.default_rng(seed)
    th = PathMCMC(chains=16, rng=rng).run(sf, iters=1500, warmup=1000, thin=5).reshape(-1, 3)
    h, s_, q = th.T
    w = q / (s_ ** 2 * -np.expm1(-2 * LOG2 / h) + q)
    hl, ww = float(np.median(h)), float(np.median(w))
    m60 = pd.Series(s).rolling(60).mean().values
    s60 = pd.Series(s).rolling(60).std().values
    out = dict(key=key, beta=beta, sd=sd, hl=hl, w=ww, in_region=bool(hl <= 20 and ww <= 0.15))
    daily, trades = {}, []
    for lab, f in COSTS.items():
        # pairbook.trade_pair charges the ACTUAL quoted spread at each fill (not a window median) and force-closes any
        # position still open at the window end, so neither the cost nor the trade list is flattered.
        net, gross, tr = trade_pair(s, ra, rb, beta, f * qa, f * qb, FORM, m60, 1.5 * s60, 4.0 * s60,
                                    news=False, hold=10 ** 9)
        out[f"z_{lab}"] = float(np.sum(net))
        out[f"gross_{lab}"] = float(np.sum(gross))
        out[f"z_trades_{lab}"] = len(tr)
        daily[f"z_{lab}"] = net
        for t in tr:
            k = t["entry"]
            trades.append(dict(key=key, rule="z", cost=lab, entry=int(k), held=int(t["exit"] - k), net=float(t["net"]),
                               gross=float(t["gross"]), hl=hl, w=ww,
                               depth=abs((s[FORM + k] - m60[FORM + k]) / s60[FORM + k]) if s60[FORM + k] > 0 else np.nan,
                               **{fn: (float(v[k]) if 0 <= k < len(v) else np.nan) for fn, v in feat.items()}))
    return out, daily, trades


if __name__ == "__main__":
    R, P, Q, mem, gics, DV, CAP = load_extra()
    dates = R.index
    starts = [np.searchsorted(dates, pd.Timestamp(f"{y}-{m:02d}-01")) for y in range(2003, 2013) for m in (1, 7)]
    jobs, meta = [], []
    for p, f in enumerate(starts):
        g = point_in_time(mem, gics, dates[f - 1])
        win = R.iloc[f - FORM:f]
        ok = [c for c in g.index if c in R.columns and win[c].notna().all() and P.iloc[f - 1].get(c, 0) >= 5]
        idx = (1 + win[ok]).cumprod().values
        idx = idx / idx[0]
        pairs = ssd_top(idx, g.reindex(ok).values, K)
        end = min(f + TRADE, len(dates))
        for rank, (i, j) in enumerate(pairs):
            a, b = ok[i], ok[j]
            seg = R[[a, b]].iloc[f - FORM:end]
            li = np.log((1 + seg).cumprod())
            beta = seg[a].iloc[:FORM].std() / seg[b].iloc[:FORM].std()
            s = (li[a] - beta * li[b]).ffill().values
            tr = slice(f, end)
            # the FULL quoted spread per leg: simtrade.trade charges c/2 per fill, so c must be the whole round trip
            # (two fills x the half-spread on each leg) = quoted_spread_a + beta x quoted_spread_b.
            qa = Q[a].iloc[tr].ffill().fillna(0.002).values
            qb = Q[b].iloc[tr].ffill().fillna(0.002).values
            # non-price state over the trading window, each relative to its own trailing 60-session median (causal)
            rel = lambda M, c: (M[c].iloc[f - 60:end] / M[c].iloc[f - 60:end].rolling(60, min_periods=20).median()).iloc[60:].values
            dv = DV[[a, b]]
            feat = dict(spread_shock=np.maximum(rel(Q, a), rel(Q, b)), volume_spike=np.maximum(rel(dv, a), rel(dv, b)),
                        logcap=np.log10(np.minimum(CAP[a].iloc[tr].values, CAP[b].iloc[tr].values) + 1),
                        vol_regime=(pd.Series(s).rolling(20).std() / pd.Series(s).rolling(252).std()).values[FORM:])
            jobs.append((f"{p}:{a}/{b}", s, R[a].iloc[tr].values, R[b].iloc[tr].values, beta, qa, qb, feat, 90000 + 1000 * p + rank))
            meta.append(dict(key=f"{p}:{a}/{b}", period=p, rank=rank, start=dates[f].date(), Y=a, X=b, group=g[a],
                             n_days=end - f, first=f))
        print(f"formation {p+1}/20 {dates[f].date()}: {len(ok)} stocks, {len(pairs)} pairs", flush=True)
    print(f"{len(jobs)} MCMC fits", flush=True)
    res = Parallel(n_jobs=8, verbose=1)(delayed(one)(*j) for j in jobs)
    M = pd.DataFrame(meta).merge(pd.DataFrame([r[0] for r in res]), on="key")
    Path("out").mkdir(exist_ok=True)
    M.to_csv("out/pairs.csv", index=False)
    rows = []
    for m, (_, d, _t) in zip(meta, res):
        i = m["first"]
        ix = dates[i:i + m["n_days"]]
        rows.append(pd.DataFrame(d, index=ix).assign(key=m["key"], period=m["period"], rank=m["rank"]))
    pd.concat(rows).to_csv("out/daily.csv.gz")
    T = pd.DataFrame([t for _, _, ts in res for t in ts]).merge(M[["key", "period", "in_region", "rank"]], on="key")
    T.to_csv("out/trades.csv", index=False)
    print(f"{len(T)} trade records")
    print("done:", len(M), "pair-periods;", int(M.in_region.sum()), "in region")
