"""Corrected multiple-testing null for "the best cell of all the ones we looked at".

The first version flipped each cell's monthly signs independently, which pretends the cells are independent. They are not: the five
variants and three books are different views of the same trades, so a good month helps many cells at once. Flipping one sign per
month per universe keeps that structure, and the max over cells is then the right null. Reported both ways to show the difference.
Cells counted: 5 variants x 3 books x 2 universes, plus the 6 volatility-targeted books = 36.
Output: out/null_best.json
"""
import json

import numpy as np
import pandas as pd

sh = lambda r: r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else np.nan
cells = {}
for u in ("crsp", "etf"):
    D = pd.read_csv(f"out/{u}_pair_daily.csv.gz", parse_dates=["date"])
    for v in D.variant.unique():
        d = D[D.variant == v]
        for b in ("LOW-W", "HIGH-W", "ALL"):
            r = (d if b == "ALL" else d[d.book == b]).groupby("date").net.mean()
            cells[(u, v, b)] = r
            if v == "primary":                                    # the volatility-targeted version of each book
                tv = r.shift(1).rolling(60).std()
                cells[(u, "vol target", b)] = (r * (r.std() / tv).clip(upper=5)).dropna()
obs = {k: sh(v) for k, v in cells.items()}
best_key = max(obs, key=lambda k: obs[k])
print(f"{len(cells)} cells; best = {best_key} at {obs[best_key]:.3f}")

rng = np.random.default_rng(7)
N = 3000
shared, indep = [], []
months = {u: np.unique(pd.concat([v for (uu, _, _), v in cells.items() if uu == u]).index.to_period("M")) for u in ("crsp", "etf")}
mper = {k: v.index.to_period("M") for k, v in cells.items()}
for _ in range(N):
    draw = {u: pd.Series(rng.choice([-1.0, 1.0], len(months[u])), index=months[u]) for u in ("crsp", "etf")}
    s_vals, i_vals = [], []
    for k, r in cells.items():
        s_vals.append(sh(r.values * draw[k[0]][mper[k]].values))
        mm = np.unique(mper[k])
        d2 = pd.Series(rng.choice([-1.0, 1.0], len(mm)), index=mm)
        i_vals.append(sh(r.values * d2[mper[k]].values))
    shared.append(np.nanmax(s_vals))
    indep.append(np.nanmax(i_vals))
shared, indep = np.array(shared), np.array(indep)
out = dict(n_cells=len(cells), best_cell=str(best_key), observed=float(obs[best_key]),
           shared=dict(median=float(np.median(shared)), p95=float(np.percentile(shared, 95)), p_value=float((shared >= obs[best_key]).mean())),
           independent=dict(median=float(np.median(indep)), p95=float(np.percentile(indep, 95)), p_value=float((indep >= obs[best_key]).mean())),
           per_cell={f"{k[0]}|{k[1]}|{k[2]}": float(v) for k, v in obs.items()})
print("shared monthly signs (correct):", {k: round(v, 3) for k, v in out["shared"].items()})
print("independent signs (too generous a null):", {k: round(v, 3) for k, v in out["independent"].items()})
json.dump(out, open("out/null_best.json", "w"), default=float, indent=1)
