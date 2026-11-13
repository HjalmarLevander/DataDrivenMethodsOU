"""Score a run of the selective pairs book as pre-registered: book returns (equal committed capital per pair), Sharpe net and gross,
LOW-W minus HIGH-W with a monthly block bootstrap, trade statistics, and net return by year.
Usage: ../../.venv/bin/python analyze_book.py crsp   (or etf)"""
import sys

import numpy as np
import pandas as pd

U = sys.argv[1] if len(sys.argv) > 1 else "crsp"
D = pd.read_csv(f"out/{U}_pair_daily.csv.gz", parse_dates=["date"])
TR = pd.read_csv(f"out/{U}_trades.csv")
P = pd.read_csv(f"out/{U}_pairs.csv")
sh = lambda r: r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else np.nan


def books(v):
    d = D[D.variant == v]
    low = d[d.book == "LOW-W"].groupby("date")[["net", "gross"]].mean()
    high = d[d.book == "HIGH-W"].groupby("date")[["net", "gross"]].mean()
    allb = d.groupby("date")[["net", "gross"]].mean()
    return {"LOW-W": low, "HIGH-W": high, "ALL": allb}


def boot_diff(a, b, n=4000, seed=0):
    """Sharpe(a) - Sharpe(b) and its SE, resampling calendar months (paired) with replacement."""
    m = a.index.to_period("M")
    months = np.unique(m)
    rng = np.random.default_rng(seed)
    groups = {k: np.flatnonzero(m == k) for k in months}
    diffs = []
    for _ in range(n):
        idx = np.concatenate([groups[k] for k in rng.choice(months, len(months))])
        diffs.append(sh(a.values[idx]) - sh(b.values[idx]))
    return sh(a.values) - sh(b.values), np.std(diffs)


rows, years = [], []
for v in D.variant.unique():
    B = books(v)
    for name, r in B.items():
        t = TR[(TR.variant == v) & ((TR.book == name) | (name == "ALL"))]
        yrs = len(r) / 252
        rows.append(dict(variant=v, book=name, net_pct_per_year=100 * r.net.mean() * 252, net_vol_pct=100 * r.net.std() * np.sqrt(252),
                         net_sharpe=sh(r.net), t=sh(r.net) * np.sqrt(yrs), gross_sharpe=sh(r.gross), gross_pct_per_year=100 * r.gross.mean() * 252,
                         trades=len(t), net_bp_per_trade=1e4 * t.net.mean(), gross_bp_per_trade=1e4 * t.gross.mean(),
                         cost_bp_per_trade=1e4 * t.cost.mean(), win_rate=(t.net > 0).mean(), days_held=(t.exit - t.entry).mean()))
        if v == "primary":
            y = r.net.groupby(r.index.year).sum() * 100
            years.append(y.rename(name))
    d, se = boot_diff(B["LOW-W"].net, B["HIGH-W"].net)
    rows[-3]["low_minus_high_sharpe"], rows[-3]["se"] = d, se
S = pd.DataFrame(rows)
S.to_csv(f"out/{U}_summary.csv", index=False)
Y = pd.concat(years, axis=1)
Y.to_csv(f"out/{U}_by_year.csv")
pd.set_option("display.width", 250)
print(S.round(3).to_string(index=False))
print("\nprimary, net return % by year (committed capital)\n", Y.round(2).to_string())
print("\npairs: median w by book", P.groupby("book").w.median().round(3).to_dict(), "| median half-life", P.groupby("book").hl.median().round(1).to_dict())
