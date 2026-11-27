"""Which assets does the MCMC posterior say the method suits, and is it right?

Reads out/screen.csv (one row per pair-year: the formation posterior, and what happened next year).
 1  Where do the candidates sit on the design map (half-life <= 20 sessions, cost <= 0.3 x sqrt2 x s)?
 2  Does the posterior verdict PREDICT the next year? Out-of-sample excess reversion and net P&L by posterior half-life and by w,
    and the paired difference between "in region" and the rest.
 3  The ranked candidates: pairs whose posterior puts them in the region most often, with what they actually earned.
Output: out/by_class.csv, out/by_bucket.csv, out/ranked.csv
"""
import numpy as np
import pandas as pd

D = pd.read_csv("out/screen.csv")
D["excess"] = D.slope - D.null
D["net"] = D[["z_net", "b_net"]].max(axis=1)        # the better of the two rules, per pair-year
pd.set_option("display.width", 250)
print(f"{len(D):,} pair-years, {D.pair.nunique()} pairs, {D.year.min()}-{D.year.max()}\n")

print("1. WHERE THE POSTERIOR PUTS THE CANDIDATES")
print(f"   posterior median half-life: 10th pct {D.hl.quantile(.1):.0f}, median {D.hl.median():.0f}, 90th pct {D.hl.quantile(.9):.0f} sessions")
print(f"   share of pair-years with half-life <= 20: {100*(D.hl<=20).mean():.1f}%   with w <= 0.15: {100*(D.w<=0.15).mean():.1f}%")
print(f"   cost ratio c/(sqrt2 s): median {D.cost_ratio.median():.4f}  (the design map's limit is 0.3, so cost is never binding for these ETFs)")
print(f"   share inside the design-map region (half-life <= 20 AND cost ratio <= 0.3): {100*D.in_region.mean():.1f}%")
K = ["hl", "w", "cost_ratio"]
cls = D.groupby("classes").agg(pair_years=("pair", "size"), hl=("hl", "median"), w=("w", "median"),
                               cost_ratio=("cost_ratio", "median"), in_region=("in_region", "mean"),
                               excess=("excess", "mean"), net=("net", "mean"), z_trades=("z_trades", "mean")).sort_values("in_region", ascending=False)
cls.round(4).to_csv("out/by_class.csv")
print("\n   by asset-class combination (in_region = share of pair-years the posterior places in the earning region)\n", cls.round(3).to_string())

print("\n2. DOES THE POSTERIOR PREDICT THE NEXT YEAR?")
for col, label, edges in (("hl", "posterior half-life", [0, 20, 40, 80, 160, 1e9]), ("w", "permanent share w", [0, .05, .15, .3, .5, 1.01])):
    D["bucket"] = pd.cut(D[col], edges)
    g = D.groupby("bucket", observed=True).agg(n=("pair", "size"), excess_slope=("excess", "mean"),
                                               excess_t=("excess", lambda v: v.mean() / v.std() * np.sqrt(len(v))),
                                               net=("net", "mean"), share_net_positive=("net", lambda v: (v > 0).mean()),
                                               trades=("z_trades", "mean"))
    g.round(4).to_csv(f"out/by_bucket_{col}.csv")
    print(f"\n   by {label}\n", g.round(3).to_string())
a, b = D[D.in_region], D[~D.in_region]
for lab, col in (("excess reversion", "excess"), ("net P&L", "net")):
    d = a[col].mean() - b[col].mean()
    se = np.sqrt(a[col].var() / len(a) + b[col].var() / len(b))
    print(f"\n   in-region minus the rest, {lab}: {d:+.4f} (t {d/se:.2f}; {len(a)} vs {len(b)} pair-years)")

print("\n3. RANKED CANDIDATES (pairs the posterior most often places in the region, >= 8 pair-years)")
r = D.groupby(["pair", "classes"]).agg(years=("year", "size"), in_region=("in_region", "mean"), hl=("hl", "median"),
                                       w=("w", "median"), cost_ratio=("cost_ratio", "median"), excess=("excess", "mean"),
                                       net_per_year=("net", "mean"), trades=("z_trades", "mean")).reset_index()
r = r[r.years >= 8].sort_values(["in_region", "net_per_year"], ascending=False)
r.round(4).to_csv("out/ranked.csv", index=False)
print(r.head(18).round(3).to_string(index=False))
print("\n   for contrast, the pairs the posterior likes least:")
print(r.tail(5).round(3).to_string(index=False))
