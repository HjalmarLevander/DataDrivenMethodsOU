"""The achievable Sharpe of each selection, from the actual daily series.

out/pairs.csv records which pairs each screen chose in each period. This rebuilds the daily returns of an equal-weight book over
those 10 pairs (each pair volatility-balanced with weights frozen from its formation window), concatenates the periods, and computes
the Sharpe on the daily series. That is what a trader holding the book would have earned, and it is NOT the same as the median of
per-period Sharpes reported earlier: the median discards the crash windows, which is where a long-only book loses its money.
Output: out/books_exact.csv, out/daily_groups.csv
"""
import numpy as np
import pandas as pd

FORM, TRADE = 252, 126
C = pd.read_csv("data/close.csv", index_col=0, parse_dates=True).drop(columns=["^VIX"])
R = C.pct_change(fill_method=None)
GOOD = R.isna().mean(1) <= 0.2
C, R = C[GOOD], R[GOOD]
dates = R.index
starts = [np.searchsorted(dates, pd.Timestamp(f"{y}-{m:02d}-01")) for y in range(2008, 2027) for m in (1, 7)]
starts = [f for f in starts if FORM <= f < len(dates) - 20]
P = pd.read_csv("out/pairs.csv")

daily = {}
for grp, g in P.groupby("group"):
    legs = []
    for per, gp in g.groupby("period"):
        f = starts[per]
        end = min(f + TRADE, len(dates))
        F, T = R.iloc[f - FORM:f], R.iloc[f:end]
        acc = []
        for pair in gp.pair:
            a, b = pair.split("/")
            va, vb = F[a].std(), F[b].std()
            wa, wb = (1 / va) / (1 / va + 1 / vb), (1 / vb) / (1 / va + 1 / vb)
            acc.append((T[a].fillna(0) * wa + T[b].fillna(0) * wb))
        legs.append(pd.concat(acc, axis=1).mean(1))                   # equal weight across the 10 pairs
    s = pd.concat(legs).sort_index()
    daily[grp] = s[~s.index.duplicated(keep="first")]
D = pd.DataFrame(daily)
D.to_csv("out/daily_groups.csv")
sh = lambda r: r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else np.nan
rows = []
for grp in ("NEG", "POS", "RAND"):
    r = D[grp].dropna()
    eq = np.cumsum(r.values)
    med = P[P.group == grp].both_sharpe.median()
    per = {lab: sh(r[str(a):str(b)]) for lab, (a, b) in
           {"2008-12": (2008, 2012), "2013-19": (2013, 2019), "2020-21": (2020, 2021), "2022-23": (2022, 2023), "2024-26": (2024, 2026)}.items()}
    rows.append(dict(group=grp, median_of_windows=med, achievable_sharpe=sh(r), ret_pct=100 * r.mean() * 252,
                     vol_pct=100 * r.std() * np.sqrt(252), worst_year=100 * r.groupby(r.index.year).sum().min(),
                     worst_dd=100 * float((np.maximum.accumulate(np.r_[0, eq]) - np.r_[0, eq]).max()), **per))
B = pd.DataFrame(rows)
B.round(3).to_csv("out/books_exact.csv", index=False)
pd.set_option("display.width", 250)
print("Each screen's book, held continuously (the achievable number) against the median-of-windows figure reported earlier\n")
print(B.round(2).to_string(index=False))
print("\nSPY over the same dates for reference:", round(sh(R["SPY"].reindex(D.index).dropna()), 2))
