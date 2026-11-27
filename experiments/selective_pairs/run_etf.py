"""U2 of the pre-registered selective pairs book: 21 iShares MSCI country ETFs that existed by 2003, plus SPY (free daily data, all
still listed). Every pair is a candidate; same pipeline and rules as U1; stated costs (one quoted spread per leg per round trip:
5 bp for the large funds, 15 bp for the rest). Walk-forward, formations every January and July 2005-2026.
Run from this folder:  PYTHONPATH=../../src caffeinate -i ../../.venv/bin/python run_etf.py
Output: out/etf_pairs.csv, out/etf_pair_daily.csv.gz, out/etf_trades.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from pairbook import FORM, K, TRADE, ssd_top
from run_crsp import run_pair

BIG = set("SPY EWJ EWZ EWG EWU EWC EWA EWY EWT EWH EWW".split())


def main():
    C = pd.read_csv("data/country_close.csv", index_col=0, parse_dates=True).ffill(limit=3)
    R = C.pct_change(fill_method=None)
    vix = pd.read_csv("../eda_etf_pairs/data/close.csv", index_col=0, parse_dates=True)["^VIX"].reindex(R.index).ffill().values
    q = {t: (0.0005 if t in BIG else 0.0015) for t in C.columns}
    dates = R.index
    starts = [np.searchsorted(dates, pd.Timestamp(f"{y}-{m:02d}-01")) for y in range(2005, 2027) for m in (1, 7)]
    starts = [f for f in starts if f < len(dates) - 20]
    jobs, meta = [], []
    for p, f in enumerate(starts):
        win = R.iloc[f - FORM:f]
        ok = [c for c in C.columns if win[c].notna().all()]
        idx = (1 + win[ok]).cumprod().values
        idx = idx / idx[0]
        pairs = ssd_top(idx, np.zeros(len(ok)), K)
        end = min(f + TRADE, len(dates))
        for i, j in pairs:
            a, b = ok[i], ok[j]
            li = np.log((1 + R[[a, b]].iloc[f - FORM:end]).cumprod())
            beta = np.polyfit(li[b].values[:FORM], li[a].values[:FORM], 1)[0]
            s = (li[a] - beta * li[b]).ffill().values
            tr = slice(f, end)
            n = end - f
            jobs.append((f"{p}:{a}/{b}", s, R[a].iloc[tr].values, R[b].iloc[tr].values, beta, np.full(n, q[a]), np.full(n, q[b]),
                         vix[tr], FORM, 5000 + 1000 * p + len(meta)))
            meta.append(dict(key=f"{p}:{a}/{b}", period=p, start=dates[f].date(), Y=a, X=b))
    print(len(starts), "formations,", len(jobs), "pair-periods", flush=True)
    res = Parallel(n_jobs=8)(delayed(run_pair)(*j) for j in jobs)
    M = pd.DataFrame(meta).merge(pd.DataFrame([r[0] for r in res]), on="key")
    M["book"] = np.where(M.w <= M.groupby("period").w.transform("median"), "LOW-W", "HIGH-W")
    Path("out").mkdir(exist_ok=True)
    M.to_csv("out/etf_pairs.csv", index=False)
    book_of = M.set_index("key").book
    daily, trades = [], []
    for m, (_, r) in zip(meta, res):
        f = starts[m["period"]]
        idx = dates[f:min(f + TRADE, len(dates))]
        for v, (net, gross, tr) in r.items():
            daily.append(pd.DataFrame(dict(date=idx, key=m["key"], period=m["period"], book=book_of[m["key"]], variant=v, net=net, gross=gross)))
            trades += [dict(key=m["key"], book=book_of[m["key"]], variant=v, **t) for t in tr]
    pd.concat(daily).to_csv("out/etf_pair_daily.csv.gz", index=False)
    pd.DataFrame(trades).to_csv("out/etf_trades.csv", index=False)
    print("done")


if __name__ == "__main__":
    main()
