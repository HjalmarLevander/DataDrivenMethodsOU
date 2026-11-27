"""EDA 3:
 (d) short-term reversal across the nine sector SPDRs (Nagel 2012: reversal returns pay for providing liquidity and are
     predictable with the VIX). Dollar-neutral weights -(r_i - mean r) / sum |r_j - mean r| on the past k sessions, held k
     sessions, gross and net of 1 bp per side; by VIX tercile at formation; k = 120 (held 20) shows the momentum side.
 (e) adaptive hedge ratios, the Kalman-book lesson: rolling-OLS hedge ratios over L sessions make the residual smaller and
     faster. Residual sd relative to cost, its AR(1) half-life, and a z-rule traded on the hedged portfolio (hedge frozen at
     entry, real daily P&L), 2010-2026.
 (f) variance ratios VR(k) of the walk-forward spreads by tier: at which horizon does reversion live? (VR < 1 = reversion)
Output: out/reversal.csv, out/adaptive_beta.csv, out/vr_by_horizon.csv
"""
import numpy as np
import pandas as pd

from universe import PAIRS, SPREAD_BP

C = pd.read_csv("data/close.csv", index_col=0, parse_dates=True)
LP = np.log(C)
pd.set_option("display.width", 250)

# (d) sector reversal ----------------------------------------------------------------------------------------------------
SEC = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]
R = C[SEC].pct_change().dropna()
vix = C["^VIX"].reindex(R.index).ffill()
rows = []
for k, hold in ((1, 1), (5, 5), (20, 20), (120, 20)):
    past = C[SEC].pct_change(k).reindex(R.index)
    rets, vx, prev = [], [], np.zeros(len(SEC))
    for i in range(k, len(R) - hold, hold):
        dev = past.iloc[i - 1] - past.iloc[i - 1].mean()                 # known at the close before the holding period
        w = -(dev / dev.abs().sum()).values
        r = (R.iloc[i:i + hold].values @ w)
        cost = np.abs(w - prev).sum() * 1e-4                              # 1 bp per side on the turnover
        prev = w
        rets.append((r.sum(), r.sum() - cost, len(r)))
        vx.append(vix.iloc[i - 1])
    g = pd.DataFrame(rets, columns=["gross", "net", "days"]).assign(vix=vx)
    ann = 252 / hold
    sh = lambda v: v.mean() / v.std() * np.sqrt(ann)
    g["tercile"] = pd.qcut(g.vix, 3, labels=["low VIX", "mid VIX", "high VIX"])
    row = dict(lookback=k, hold=hold, gross_pct_per_year=100 * g.gross.mean() * ann, net_pct_per_year=100 * g.net.mean() * ann,
               gross_sharpe=sh(g.gross), net_sharpe=sh(g.net))
    for t, h in g.groupby("tercile", observed=True):
        row[f"net_sharpe_{t}"] = sh(h.net)
        row[f"net_pct_{t}"] = 100 * h.net.mean() * ann
    rows.append(row)
D = pd.DataFrame(rows)
D.to_csv("out/reversal.csv", index=False)
print("(d) cross-sectional reversal, nine sector SPDRs, 2003-2026 (k = lookback sessions)\n", D.round(2).to_string(index=False))


# (e) adaptive hedge ratios ----------------------------------------------------------------------------------------------
def roll_beta(y, x, L):
    my, mx = y.rolling(L).mean(), x.rolling(L).mean()
    b = ((y * x).rolling(L).mean() - my * mx) / ((x * x).rolling(L).mean() - mx * mx)
    return b, my - b * mx


def zrule(u, ry, rx, beta, c, start):
    """z on the residual's own rolling 60-session mean/sd; enter at |z| >= 1.5, exit when z crosses 0; P&L of the hedged
    portfolio with the hedge ratio frozen at entry, filled at the next close, per unit of gross notional."""
    z = ((u - u.rolling(60).mean()) / u.rolling(60).std()).values
    ry, rx, beta = ry.values, rx.values, beta.values
    pos, b0, pnl, n = 0, 0.0, np.zeros(len(z)), 0
    for t in range(start, len(z) - 1):
        if pos != 0:
            pnl[t + 1] = pos * (ry[t + 1] - b0 * rx[t + 1]) / (1 + abs(b0))
            if np.sign(z[t]) != -pos or not np.isfinite(z[t]):          # crossed the centre: exit at the next close
                pnl[t + 1] -= c / 2 / (1 + abs(b0))
                pos = 0
        elif np.isfinite(z[t]) and abs(z[t]) >= 1.5:
            pos, b0, n = -int(np.sign(z[t])), beta[t], n + 1
            pnl[t + 1] -= c / 2 / (1 + abs(b0))
    return pnl, n


rows = []
for y, x in (("V", "MA"), ("KO", "PEP"), ("UNP", "CSX"), ("EWA", "EWC"), ("XLF", "VFH"), ("ITB", "XHB")):
    d = LP[[y, x]].dropna()
    ry, rx = d[y].diff(), d[x].diff()
    for L in (20, 60, 120, 250, 504):
        b, a = roll_beta(d[y], d[x], L)
        u = d[y] - a - b * d[x]                                         # residual at the end of each window (filter-like)
        uu = u.dropna().values
        bb = np.polyfit(uu[:-1] - uu[:-1].mean(), np.diff(uu), 1)[0]
        c = (SPREAD_BP[y] + b.median() * SPREAD_BP[x]) * 1e-4
        start = max(np.searchsorted(d.index, pd.Timestamp("2010-01-01")), L + 60)
        pnl, n = zrule(u, ry, rx, b, c, start)
        p = pnl[start:]
        rows.append(dict(pair=f"{y}/{x}", window=L, residual_sd_bp=1e4 * np.nanstd(uu), cost_over_sd=c / np.nanstd(uu),
                         ar1_half_life=np.log(2) / -np.log1p(bb) if -1 < bb < 0 else np.inf,
                         trades_per_year=n / (len(p) / 252), net_sharpe=p.mean() / p.std() * np.sqrt(252),
                         net_pct_per_year=100 * p.sum() / (len(p) / 252)))
E = pd.DataFrame(rows)
E.to_csv("out/adaptive_beta.csv", index=False)
print("\n(e) rolling-OLS hedge ratio over L sessions: residual size, speed and z-rule result, 2010-2026\n",
      E.pivot(index="pair", columns="window", values="net_sharpe").round(2).to_string(), "\nresidual half-life (sessions)\n",
      E.pivot(index="pair", columns="window", values="ar1_half_life").round(1).to_string(), "\ncost / residual sd\n",
      E.pivot(index="pair", columns="window", values="cost_over_sd").round(3).to_string())

# (f) variance ratio by horizon -----------------------------------------------------------------------------------------
P = pd.read_csv("out/pair_years.csv")
rows = []
for (y, x, tier) in PAIRS:
    d = LP[[y, x]].dropna()
    for Y in range(2006, 2027):
        r = P[(P.pair == f"{y}/{x}") & (P.year == Y)]
        if r.empty:
            continue
        st = (d[y] - r.beta.iloc[0] * d[x])[d.index.year == Y].values
        dd = np.diff(st)
        rows += [dict(tier=tier, k=k, vr=np.var(st[k:] - st[:-k]) / (k * np.var(dd))) for k in (2, 5, 10, 20, 60)]
V = pd.DataFrame(rows).groupby(["tier", "k"]).vr.median().unstack()
V.to_csv("out/vr_by_horizon.csv")
# a random walk's VR(k) in one year of data is biased below 1 too; simulate it for the same sample length
sim = np.random.default_rng(0).standard_normal((2000, 252)).cumsum(1)
V.loc["random walk (null)"] = [np.median([np.var(s[k:] - s[:-k]) / (k * np.var(np.diff(s))) for s in sim]) for k in (2, 5, 10, 20, 60)]
print("\n(f) median variance ratio VR(k) of the out-of-sample spreads (1 = random walk; < 1 = reversion)\n", V.round(3).to_string())
