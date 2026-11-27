"""Would a bigger book help? The Sharpe of n equally weighted pairs is SR_pair x sqrt(n / (1 + (n - 1) rho)), where rho is the
average correlation between pair P&L streams. So the measured rho sets the ceiling, and it needs no new run.

Measures, per universe (primary rule): the Sharpe of a single pair, the average pairwise correlation of overlapping pair P&L, the
implied book Sharpe at 30 / 60 / 200 / 500 pairs, and the effective number of independent bets. Output: out/diversification.json
"""
import json
from itertools import combinations

import numpy as np
import pandas as pd

sh = lambda r: r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else np.nan
out = {}
for u in ("crsp", "etf"):
    D = pd.read_csv(f"out/{u}_pair_daily.csv.gz", parse_dates=["date"])
    d = D[D.variant == "primary"]
    W = d.pivot_table(index="date", columns="key", values="net", aggfunc="mean")
    # average pairwise correlation among pairs that overlap in time (same formation period), on their common days
    rng = np.random.default_rng(0)
    cors = []
    for p, g in d.groupby("period"):
        keys = g.key.unique()
        if len(keys) < 2:
            continue
        X = W.loc[W.index.isin(g.date.unique()), keys].fillna(0.0)
        X = X.loc[:, X.std() > 0]
        if X.shape[1] < 2:
            continue
        C = np.corrcoef(X.values.T)
        iu = np.triu_indices(C.shape[0], 1)
        cors += list(C[iu][np.isfinite(C[iu])])
    rho = float(np.mean(cors))
    pair_sr = float(np.nanmedian([sh(W[k].dropna()) for k in W.columns if W[k].notna().sum() > 40]))
    # the single-pair Sharpe implied by the measured 30-pair book, so the projection starts from what we actually ran
    book30 = sh(d[d.book == "LOW-W"].groupby("date").net.mean())
    implied_pair = book30 / np.sqrt(30 / (1 + 29 * rho))
    proj = {str(n): float(implied_pair * np.sqrt(n / (1 + (n - 1) * rho))) for n in (30, 60, 200, 500, 2000)}
    out[u] = dict(rho=rho, median_single_pair_sharpe=pair_sr, measured_book30_sharpe=float(book30),
                  implied_single_pair_sharpe=float(implied_pair), projected_book_sharpe=proj,
                  effective_bets_at_200=float(200 / (1 + 199 * rho)), ceiling=float(implied_pair / np.sqrt(rho)) if rho > 0 else np.inf)
    print(f"\n{u}: average pair-to-pair correlation {rho:.4f}; measured 30-pair book Sharpe {book30:.3f}")
    print(f"  implied single-pair Sharpe {implied_pair:.3f}; projected book Sharpe " +
          ", ".join(f"{n} pairs {v:.2f}" for n, v in proj.items()))
    print(f"  effective independent bets at 200 pairs: {out[u]['effective_bets_at_200']:.1f}; ceiling as pairs -> inf: {out[u]['ceiling']:.2f}")
json.dump(out, open("out/diversification.json", "w"), default=float, indent=1)
