"""How precisely did we measure these Sharpe ratios, and is 0.5 inside the error bars?

(1) Sharpe with its standard error (asymptotic and a monthly block bootstrap), the 95% interval, and the years of data a true
    Sharpe of 0.3 / 0.5 / 1.0 would need to reach t = 2.
(2) Multiple testing: 30 cells were run (5 variants x 3 books x 2 universes), so the best one is selected. The null distribution of
    "the best of 30 cells" comes from the same books with their signs randomized by month (the edge removed, the structure kept).
(3) Concentration: how much of each book's return comes from its two best years.
(4) Time in market, and what leverage a 10% annual return would need.
(5) Risk scaling, both causal: divide each day's positions by the number of pairs on (known at the time), and target constant
    volatility from the book's own trailing 60-day volatility. Neither changes the trades, only the size.
Output: out/stats.json
"""
import json

import numpy as np
import pandas as pd

sh = lambda r: r.mean() / r.std() * np.sqrt(252) if len(r) > 2 and r.std() > 0 else np.nan
YEARS = {"crsp": None, "etf": None}
books, active, out = {}, {}, {}

for u in ("crsp", "etf"):
    D = pd.read_csv(f"out/{u}_pair_daily.csv.gz", parse_dates=["date"])
    for v in D.variant.unique():
        d = D[D.variant == v]
        for b in ("LOW-W", "HIGH-W", "ALL"):
            x = d if b == "ALL" else d[d.book == b]
            books[(u, v, b)] = x.groupby("date").net.mean()
            if v == "primary":
                active[(u, b)] = x.assign(on=x.net != 0).groupby("date").on.sum()
    YEARS[u] = len(books[(u, "primary", "ALL")]) / 252


def se_asym(r):
    """Lo (2002) iid standard error of an annualised Sharpe."""
    s, n = sh(r), len(r) / 252
    return np.sqrt((1 + s * s / 2) / n)


def se_block(r, n=4000, seed=1):
    m = r.index.to_period("M")
    months = np.unique(m)
    g = {k: np.flatnonzero(m == k) for k in months}
    rng = np.random.default_rng(seed)
    vals = [sh(r.values[np.concatenate([g[k] for k in rng.choice(months, len(months))])]) for _ in range(n)]
    return float(np.nanstd(vals)), float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))

rows = []
for (u, v, b), r in books.items():
    s = sh(r)
    sb, lo, hi = se_block(r)
    rows.append(dict(universe=u, variant=v, book=b, years=len(r) / 252, sharpe=s, se_asymptotic=se_asym(r), se_block=sb,
                     ci_lo=lo, ci_hi=hi, t=s * np.sqrt(len(r) / 252), half_in_ci=lo <= 0.5 <= hi, zero_in_ci=lo <= 0 <= hi))
S = pd.DataFrame(rows)
out["cells"] = S.round(4).to_dict("records")
print("Sharpe, standard error and 95% interval (monthly block bootstrap)")
print(S[S.variant == "primary"].round(3).to_string(index=False))
print("\nbest cells by measured Sharpe")
print(S.sort_values("sharpe", ascending=False).head(6).round(3).to_string(index=False))

out["years_to_t2"] = {f"true Sharpe {s}": (2 / s) ** 2 for s in (0.26, 0.3, 0.5, 1.0)}
print("\nyears of data for t = 2:", {k: round(v, 1) for k, v in out["years_to_t2"].items()})

# (2) the best of 30 cells under the null
rng = np.random.default_rng(2)
best_null = []
keys = list(books)
for _ in range(2000):
    vals = []
    for k in keys:
        r = books[k]
        m = r.index.to_period("M")
        flip = pd.Series(rng.choice([-1.0, 1.0], len(np.unique(m))), index=np.unique(m))
        vals.append(sh(r.values * flip[m].values))
    best_null.append(np.nanmax(vals))
best_null = np.array(best_null)
obs_best = S.sharpe.max()
out["best_of_30"] = dict(observed=float(obs_best), null_median=float(np.median(best_null)), null_p95=float(np.percentile(best_null, 95)),
                         p_value=float((best_null >= obs_best).mean()))
print("\nbest of the 30 cells:", {k: round(v, 3) for k, v in out["best_of_30"].items()})

# (3) concentration, (4) time in market
conc = []
for (u, b), on in active.items():
    r = books[(u, "primary", b)]
    y = r.groupby(r.index.year).sum()
    top2 = y.nlargest(2).sum() / y.sum() if y.sum() > 0 else np.nan
    conc.append(dict(universe=u, book=b, total_pct=100 * y.sum(), top2_years_share=top2, positive_years=int((y > 0).sum()),
                     years=len(y), mean_pairs_on=float(on.mean()), share_days_any_on=float((on > 0).mean()),
                     pct_per_year_committed=100 * r.mean() * 252, vol_pct=100 * r.std() * np.sqrt(252)))
C = pd.DataFrame(conc)
out["concentration"] = C.round(4).to_dict("records")
print("\nconcentration and time in market (primary)\n", C.round(3).to_string(index=False))

# (5) causal risk scaling
scaled = []
for (u, b), on in active.items():
    r = books[(u, "primary", b)]
    n_pairs = 30 if b != "ALL" else 60
    eq = (r * (n_pairs / on.reindex(r.index).replace(0, np.nan)).clip(upper=10)).fillna(0)   # 1 / number of pairs on
    tv = r.shift(1).rolling(60).std()
    vt = (r * (r.std() / tv).clip(upper=5)).dropna()                                         # trailing-volatility target
    scaled.append(dict(universe=u, book=b, raw=sh(r), equal_risk=sh(eq), vol_target=sh(vt)))
R = pd.DataFrame(scaled)
out["risk_scaling"] = R.round(4).to_dict("records")
print("\ncausal risk scaling (primary, Sharpe)\n", R.round(3).to_string(index=False))

# combined low-w books on common dates
a, b = books[("crsp", "primary", "LOW-W")], books[("etf", "primary", "LOW-W")]
j = pd.concat([a, b], axis=1, keys=["stocks", "etf"]).dropna()
out["combined"] = dict(start=str(j.index.min().date()), end=str(j.index.max().date()), corr=float(j.corr().iloc[0, 1]),
                       sharpe=sh(j.mean(1)), se=se_asym(j.mean(1)))
print("\ncombined low-w books:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out["combined"].items()})
json.dump(out, open("out/stats.json", "w"), default=float, indent=1)
