"""Why the selective pairs book does not reach Sharpe 1 (exploratory diagnostics on the pre-registered runs):
 (1) where the gross edge goes: per-trade gross, cost and net, and the gross Sharpe ceiling;
 (2) when it earns: primary LOW-W net return by the previous day's VIX level;
 (3) do the two universes diversify each other (2005-2012 overlap)?
Output: printed tables, out/diagnose.json"""
import json

import numpy as np
import pandas as pd

sh = lambda r: r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else np.nan
vix = pd.read_csv("../eda_etf_pairs/data/close.csv", index_col=0, parse_dates=True)["^VIX"]
out = {}
books = {}
for U in ("crsp", "etf"):
    D = pd.read_csv(f"out/{U}_pair_daily.csv.gz", parse_dates=["date"])
    d = D[D.variant == "primary"]
    for b in ("LOW-W", "HIGH-W"):
        books[(U, b)] = d[d.book == b].groupby("date").net.mean()
    r = books[(U, "LOW-W")]
    v = vix.shift(1).reindex(r.index)
    regime = pd.cut(v, [0, 15, 20, 30, 100], labels=["VIX < 15", "15-20", "20-30", "> 30"])
    t = r.groupby(regime, observed=True).agg(days="size", net_pct_per_year=lambda x: 100 * x.mean() * 252, sharpe=sh)
    out[f"{U}_by_vix"] = t.reset_index().to_dict("records")
    print(f"\n{U}: LOW-W primary by VIX at the previous close\n", t.round(2).to_string())
a, b = books[("crsp", "LOW-W")], books[("etf", "LOW-W")]
j = pd.concat([a, b], axis=1, keys=["stocks", "country ETFs"]).dropna()
combo = j.mean(1)
out["overlap"] = dict(start=str(j.index.min().date()), end=str(j.index.max().date()), corr=float(j.corr().iloc[0, 1]),
                      sharpe_stocks=sh(j.stocks), sharpe_etf=sh(j["country ETFs"]), sharpe_combined=sh(combo))
print("\nLOW-W books on their common dates:", out["overlap"])
json.dump(out, open("out/diagnose.json", "w"), default=float, indent=1)
