"""Where does the method work? Trade-level analysis of the wide stock screen (development data 2001-2012 only).

EXPLORATORY. Several features and cut-points are examined here, so any combined rule found at the end is selected in sample and
is a hypothesis for a pre-registered test, not a result. The honest comparisons are the univariate buckets, each stated with its
standard error, and the share of trades in each.
 1  Does the posterior's in-region condition pick profitable pairs in a 300-pair universe?
 2  Which non-price feature at entry predicts the trade's outcome, and with what sign?
 3  At which cost level does the whole thing turn positive?
Output: out/by_region.csv, out/by_feature.csv
"""
import numpy as np
import pandas as pd

T = pd.read_csv("out/trades.csv")
M = pd.read_csv("out/pairs.csv")
pd.set_option("display.width", 250)
print(f"{len(T):,} trade records, {M.key.nunique():,} pair-periods, {int(M.in_region.sum()):,} in region "
      f"({100*M.in_region.mean():.1f}%)\n")


def stat(x, col="net"):
    n = len(x)
    if n < 20:
        return pd.Series(dict(trades=n, net_bp=np.nan, t=np.nan, win=np.nan, held=np.nan))
    return pd.Series(dict(trades=n, net_bp=1e4 * x[col].mean(), t=x[col].mean() / (x[col].std() / np.sqrt(n)),
                          win=(x[col] > 0).mean(), held=x.held.mean()))


print("1. THE POSTERIOR'S VERDICT, in a 300-pair universe (net basis points per trade)")
rows = []
for (cost, rule, reg), g in T.groupby(["cost", "rule", "in_region"]):
    rows.append(dict(cost=cost, rule=rule, in_region=reg, **stat(g)))
B = pd.DataFrame(rows)
B.round(3).to_csv("out/by_region.csv", index=False)
print(B.pivot_table(index=["cost", "rule"], columns="in_region", values=["net_bp", "t", "trades"]).round(2).to_string())

print("\n   and by the Gatev distance rank the pair came in at (the earlier book used only the closest 60):")
T["rank_bucket"] = pd.cut(T["rank"], [-1, 59, 119, 199, 299], labels=["1-60", "61-120", "121-200", "201-300"])
print(T[T.cost == "half"].groupby(["rule", "rank_bucket"], observed=True).apply(stat, include_groups=False).round(2).to_string())

print("\n2. NON-PRICE STATE AT ENTRY (cost = half the quoted spread; both rules pooled)")
print("   Note: a cost level shifts every bucket by about the same amount, so the ORDERING across buckets is robust to it;")
print("   the levels are not. Sub-$1bn names are excluded: 129 trades there showed +415 bp, which is illiquidity and stale")
print("   quotes rather than edge.")
H = T[(T.cost == "half") & (T.logcap > 6.0)].copy()
feats = {"spread_shock": ("quoted spread vs its 60-day median", [0, .9, 1.1, 1.5, 99]),
         "volume_spike": ("dollar volume vs its 60-day median", [0, .8, 1.2, 2.0, 99]),
         "vol_regime": ("spread vol, 20-day vs 252-day", [0, .7, 1.0, 1.4, 99]),
         "logcap": ("smaller leg's market cap (log10, $thousands)", [0, 6.0, 6.7, 7.3, 99]),
         "depth": ("|z| at entry", [0, 1.7, 2.0, 2.5, 99]),
         "w": ("posterior permanent share w", [0, .05, .15, .3, 1.01]),
         "hl": ("posterior half-life", [0, 10, 20, 40, 1e9])}
out = []
for f, (label, edges) in feats.items():
    if f not in H:
        continue
    H["b"] = pd.cut(H[f], edges)
    g = H.groupby("b", observed=True).apply(stat, include_groups=False)
    g.insert(0, "feature", label)
    out.append(g.reset_index().rename(columns={"b": "bucket"}))
    print(f"\n   {label}\n{g.round(2).to_string()}")
pd.concat(out).round(3).to_csv("out/by_feature.csv", index=False)

print("\n   is the worst bucket just 2008? (high recent volatility, net bp by year)")
H["yr"] = pd.to_datetime(H.key.map(M.set_index("key").start)).dt.year if "start" in M else np.nan
hi = H[H.vol_regime > 1.4]
if len(hi) > 20 and hi.yr.notna().any():
    print(hi.groupby("yr").apply(stat, include_groups=False).round(1).to_string())

print("\n3. COST LEVEL (all trades, both rules)")
for rule in sorted(T.rule.unique()):
    r = [f"{c}: {1e4*T[(T.cost==c)&(T.rule==rule)].net.mean():+6.2f} bp" for c in ("crossing", "half", "quarter")]
    print(f"   {'z-rule' if rule=='z' else 'Bertram band'}:  " + " | ".join(r))
