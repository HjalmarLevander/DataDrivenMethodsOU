"""Does the stock-vs-sector-ETF residual mean-revert in a TRADABLE way?  Development years 2001-2012 only (DECISIONS 2026-10-22).

Avellaneda & Lee (2010) construction. For each S&P 500 member on each day t (point-in-time membership, point-in-time GICS -> SPDR ETF):
  1. regress the stock's last 60 daily returns on its sector ETF's: r = a + beta r_etf + e
  2. X = cumulative residual over the window; AR(1) on X gives b = e^{-kappa/252}, centre m, stationary sd s_eq
  3. s-score = (X_last - m) / s_eq: how stretched the spread is, in its own stationary sds (OU deviation)
Outcome: the spread's return over the next h days, sum of (r - beta r_etf) on t+1..t+h, beta frozen at t (what a long-stock /
short-beta-ETF position earns). Prices above $5 only.
  (a) Fama-MacBeth: each day, the cross-sectional slope of the outcome on the s-score; mean over days, Newey-West t (lag h).
      Negative = reversion.
  (b) promised vs realised: the fitted OU says the spread gives back (1 - e^{-kappa h/252}) of its deviation; compare with what it does.
  (c) decile trade: each day, long the spread in the lowest s-score decile and short it in the highest; mean h-day return per position,
      gross and net of the round-trip bid-ask cost of both legs (2 x half-spread of the stock + 2 x beta x half-spread of the ETF).
Also reported for the "fast" subset Avellaneda & Lee trade (fitted reversion time < 30 days, i.e. kappa > 252/30).
"""
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view as win

from ouspread.data.equity import load, panels

W, HZ, START, END = 60, (1, 5, 10, 20), "2001-01-01", "2012-12-31"
p = panels(load(), "2000-06-01", "2013-02-15")                     # 60-day warm-up before and 20-day outcomes after the period
R, mem, etf, HS, P = p["R"], p["member"], p["etf"], p["HS"], p["P"]
dates = R.index; T = len(dates); keep = (dates >= START) & (dates <= END)
rows = []
for col in R.columns:
    r = R[col].values
    if not mem[col].values[keep].any():
        continue
    for e_id in pd.unique(etf[col].dropna()):
        on = (etf[col].values == e_id) & mem[col].values & keep & (P[col].values > 5)
        if not on.any():
            continue
        re = R[e_id].values; ok = np.isfinite(r) & np.isfinite(re)
        rw, ew = win(np.where(ok, r, np.nan), W), win(np.where(ok, re, np.nan), W)      # row k = window ending at day k + W - 1
        t_idx = np.arange(W - 1, T); sel = on[t_idx] & np.isfinite(rw).all(1) & np.isfinite(ew).all(1)
        if not sel.any():
            continue
        rw, ew, t_idx = rw[sel], ew[sel], t_idx[sel]
        em, rm = ew.mean(1, keepdims=True), rw.mean(1, keepdims=True)
        beta = ((ew - em) * (rw - rm)).sum(1) / ((ew - em) ** 2).sum(1)
        res = (rw - rm) - beta[:, None] * (ew - em); X = res.cumsum(1)
        a, b = X[:, :-1], X[:, 1:]; am, bm = a.mean(1, keepdims=True), b.mean(1, keepdims=True)
        phi = ((a - am) * (b - bm)).sum(1) / ((a - am) ** 2).sum(1)
        icpt = bm[:, 0] - phi * am[:, 0]; zeta = b - icpt[:, None] - phi[:, None] * a
        good = (phi > 0) & (phi < 1)
        m = icpt / (1 - phi); s_eq = np.sqrt(zeta.var(1) / (1 - phi ** 2)); s = (X[:, -1] - m) / s_eq
        kappa = -np.log(np.where(good, phi, np.nan)) * 252
        for k, t in enumerate(t_idx):
            if not good[k] or t + max(HZ) >= T:
                continue
            fut = r[t + 1:t + 1 + max(HZ)] - beta[k] * re[t + 1:t + 1 + max(HZ)]
            cum = np.nancumsum(fut)
            rows.append((dates[t], col, s[k], kappa[k], s_eq[k], beta[k], *[cum[h - 1] for h in HZ],
                         2 * HS[col].values[t] + 2 * abs(beta[k]) * HS[e_id].values[t]))
df = pd.DataFrame(rows, columns=["date", "permno", "s", "kappa", "s_eq", "beta"] + [f"f{h}" for h in HZ] + ["cost"])
df["s"] = df.s.clip(-4, 4); df.to_parquet("results/20261022_equity_qualification.parquet", index=False)
print(f"{len(df):,} stock-days, {df.permno.nunique()} stocks, {df.date.nunique()} days; median fitted reversion time "
      f"{np.nanmedian(252 / df.kappa):.1f} days; median round-trip cost {df.cost.median() * 1e4:.1f} bp\n")


def nw_t(x, lag):
    x = np.asarray(x, float); x = x[np.isfinite(x)]; n = len(x); u = x - x.mean()
    v = u @ u / n + 2 * sum((1 - l / (lag + 1)) * (u[l:] @ u[:-l]) / n for l in range(1, lag + 1))
    return x.mean() / np.sqrt(v / n)


for lab, d in (("all", df), ("fast (reversion time < 30 days)", df[df.kappa > 252 / 30])):
    print(f"--- {lab}: {len(d):,} stock-days ---")
    for h in HZ:
        sl = d.groupby("date").apply(lambda g: np.polyfit(g.s, g[f"f{h}"], 1)[0] if len(g) > 20 else np.nan)
        promised = float(np.nanmedian(1 - np.exp(-d.kappa * h / 252)))
        realised = float(np.median(-(d[f"f{h}"] / (d.s * d.s_eq))[d.s.abs() > 1]))
        q = d.groupby("date").s.transform(lambda x: pd.qcut(x.rank(method="first"), 10, labels=False))
        lo, hi = d[q == 0], d[q == 9]
        gross = np.r_[lo[f"f{h}"].values, -hi[f"f{h}"].values]; cost = np.r_[lo.cost.values, hi.cost.values]
        print(f"  h={h:2d}: FM slope {np.nanmean(sl) * 1e4:+6.1f} bp per unit s (NW t {nw_t(sl, h):+5.1f}) | promised give-back {promised:.0%}, "
              f"realised {realised:+.0%} | decile trade per position: gross {np.mean(gross) * 1e4:+5.1f} bp, net {np.nanmean(gross - cost) * 1e4:+5.1f} bp")
