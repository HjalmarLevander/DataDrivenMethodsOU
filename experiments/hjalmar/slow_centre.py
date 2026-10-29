"""A very slow Kalman local-level centre on each contract's own price (pre-registered, DECISIONS 2026-10-24).  Development 2010-2017.

Filter with R = 1, Q = K^2 / (1 - K), K = 1 - 2^(-1/h) (steady-state gain for half-life h); Q = 0 is the running mean. Same days, outcome and
kappa as kalman_centre_report.py: slope of the realised h-session change on the predicted give-back (1 - e^{-kappa h})(centre - X_t).
Usage: python slow_centre.py
"""
import numpy as np
import pandas as pd

from ouspread.backtest.proposal import Config, Fits
from ouspread.data.pull import REPO_ROOT, calendar


cfg, CAL = Config(), calendar(); POS = pd.Series(np.arange(len(CAL)), CAL)
OUT = REPO_ROOT / "results" / "20261024_kalman_centre"; HL = (126, 252, 500, 1000, np.inf)


def ols_hac(x, y, lag):
    X = np.c_[np.ones_like(x), x]; b = np.linalg.solve(X.T @ X, X.T @ y); e = y - X @ b; u = X * e[:, None]
    S = u.T @ u + sum((1 - l / (lag + 1)) * (u[l:].T @ u[:-l] + u[:-l].T @ u[l:]) for l in range(1, lag + 1))
    V = np.linalg.inv(X.T @ X) @ S @ np.linalg.inv(X.T @ X); return b[1], np.sqrt(V[1, 1]), len(x)


def local_level(x, q):
    m, P, out = x[0], 1.0, np.empty(len(x)); out[0] = m
    for i in range(1, len(x)):
        Pp = P + q; K = Pp / (Pp + 1.0); m += K * (x[i] - m); P = (1 - K) * Pp; out[i] = m
    return out


for kind, name in (("G", "gasoline"), ("D", "distillate")):
    f = Fits(kind, cfg); rec = pd.read_parquet(OUT / f"centre_{kind}.parquet")
    rec = rec[(rec.date >= "2010-01-01") & (rec.date <= "2017-12-31")].iloc[::5].reset_index(drop=True)
    paths = {}
    for M in rec.M.unique():
        s = f.series[M].level; paths[M] = {h: pd.Series(local_level(s.values, 0.0 if np.isinf(h) else (lambda K: K * K / (1 - K))(1 - 2 ** (-1 / h))), s.index) for h in HL}
    rows = []
    for r in rec.itertuples():
        pm = f.mcmc(r.M, r.at); h = min(cfg.hold, r.left - cfg.lag - cfg.buffer); j = POS[r.date]; s = f.series[r.M].level
        rows.append(dict(date=r.date, h=h, y=s.get(CAL[j + 1 + h], np.nan) - s.get(CAL[j + 1], np.nan), X=r.X, kappa=float(np.median(pm["kappa"])),
                         **{"constant (proposal)": float(np.median(pm["mu"]))}, **{f"slow h={h_}": paths[r.M][h_].get(r.date, np.nan) for h_ in HL}))
    D = pd.DataFrame(rows).dropna(); print(f"\n=== {name}: {len(D)} days (every 5th eligible session, 2010-17) ===")
    for k in ["constant (proposal)"] + [f"slow h={h_}" for h_ in HL]:
        x = ((1 - np.exp(-D.kappa * D.h)) * (D[k] - D.X)).values; b, se, n = ols_hac(x, D.y.values, 4)
        pe = {yr: ols_hac(x[g.index], D.y.values[g.index], 2)[0] for yr, g in D.groupby(D.date.dt.year) if len(g) > 12}
        print(f"  {k:20s} slope {b:+.2f} (se {se:.2f}, t {b / se:+.1f}) | predicted sd {x.std():.2f} vs realised sd {D.y.std():.2f} | by year: " + " ".join(f"{yr % 100:02d}:{v:+.1f}" for yr, v in pe.items()))
    print(f"  centre differences vs constant (median |c - c_const| in $/bbl): " + ", ".join(f"h={h_}: {(D[f'slow h={h_}'] - D['constant (proposal)']).abs().median():.2f}" for h_ in HL))
