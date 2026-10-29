"""Fit checks and the primary calibration test for the Kalman centre (pre-registered, DECISIONS 2026-10-24 v2 + amendment).  2010-2017.

Fit checks: EM convergence; Q, S2, R, gain over time; adaptation half-life of the centre (from the gain) vs the stretch's half-life
ln2/kappa; chasing ratio sd(X - Kalman centre) / sd(X - proposal's constant centre).
Primary: every 5th eligible session, realised change of the held contract from the fill (t+1) over h = min(20, left - 1 - 5) sessions,
y, on the model's predicted (1 - e^{-kappa h})(centre - X_t), for each centre, on the common set of days. Slope b (1 = the OU give-back is
right, 0 = no information) with Newey-West (lag 4) t. Controls: proposal's constant 252-session MCMC centre, rolling median 252, seasonal
(same delivery month, same days to expiry, prior 3 years), curve-implied (contract 6 months out); kappa for controls = the proposal's.
Secondary (the 189 stretch triggers, 2010-17 part): same slope per centre; AUC of |X - centre| / s against "the reversal trade wins".
Usage: python kalman_centre_report.py
"""
import numpy as np
import pandas as pd

from ouspread.backtest.proposal import Config, Fits
from ouspread.data.pull import REPO_ROOT, calendar

cfg, CAL = Config(), calendar(); POS = pd.Series(np.arange(len(CAL)), CAL)
OUT = REPO_ROOT / "results" / "20261024_kalman_centre"; rng = np.random.default_rng(0)


def ols_hac(x, y, lag):
    X = np.c_[np.ones_like(x), x]; b = np.linalg.solve(X.T @ X, X.T @ y); e = y - X @ b; u = X * e[:, None]
    S = u.T @ u + sum((1 - l / (lag + 1)) * (u[l:].T @ u[:-l] + u[:-l].T @ u[l:]) for l in range(1, lag + 1))
    V = np.linalg.inv(X.T @ X) @ S @ np.linalg.inv(X.T @ X); return b[1], np.sqrt(V[1, 1]), len(x)


def auc(x, y):
    x, y = np.asarray(x, float), np.asarray(y, bool)
    if y.all() or not y.any():
        return np.nan
    r = pd.Series(x).rank().values; return (r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())


def lvl(f, M, d):
    s = f.series.get(M); return np.nan if s is None else s.level.get(d, np.nan)


def centres(f, r):
    """Every candidate centre for one record, plus its kappa."""
    M, t, at = r.M, r.date, r.at; pm = f.mcmc(M, at); kp = float(np.median(pm["kappa"]))
    ser = f.series[M].level; roll = np.median(ser[ser.index <= t].values[-cfg.window:])
    seas = [f.series[M - 12 * k].level[f.series[M - 12 * k].left == r.left].iloc[0] for k in (1, 2, 3)
            if (M - 12 * k) in f.series and (f.series[M - 12 * k].left == r.left).any()]
    return {"Kalman": (r.centre, r.kappa_post), "constant (proposal)": (float(np.median(pm["mu"])), kp), "rolling median": (roll, kp),
            "seasonal": (np.mean(seas) if seas else np.nan, kp), "curve-implied": (lvl(f, M + 6, t), kp)}, float(np.median(pm["s"]))


for kind, name in (("G", "gasoline"), ("D", "distillate")):
    f = Fits(kind, cfg); rec = pd.read_parquet(OUT / f"centre_{kind}.parquet"); log = pd.read_parquet(OUT / f"em_log_{kind}.parquet")
    rec = rec[(rec.date >= "2010-01-01") & (rec.date <= "2017-12-31")].reset_index(drop=True)
    lg = log[(log.date >= "2010-01-01") & (log.date <= "2017-12-31")]
    print(f"\n{'=' * 8} {name}: {len(rec)} eligible sessions with a Kalman posterior (2010-17), {lg.shape[0]} EM fits {'=' * 8}")
    # ---- fit checks
    cons = np.array([float(np.median(f.mcmc(r.M, r.at)["mu"])) for r in rec.itertuples()])
    ratio = (rec.X - rec.centre).std() / (rec.X - cons).std(); hl_a = np.log(0.5) / np.log1p(-rec.gain.clip(1e-9, 1 - 1e-9)); hl_s = np.log(2) / rec.kappa_post
    print(f"EM: converged {lg.converged.mean():.0%} of sessions (median iterations {lg.iters.median():.0f}); Q median {lg.Q.median():.4f} $^2/session "
          f"(sd {np.sqrt(lg.Q.median()):.2f} $/session), S2 median {lg.S2.median():.1f}, R median {lg.R.median():.4f}; kappa used median half-life {np.log(2) / lg.kappa_used.median():.0f} sessions")
    print(f"Q by year: " + " ".join(f"{y % 100:02d}:{q:.3f}" for y, q in lg.groupby(lg.date.dt.year).Q.median().items()))
    print(f"centre adaptation half-life (from the gain): median {hl_a.median():.0f} sessions vs stretch half-life median {hl_s.median():.0f}; "
          f"adaptation slower than the stretch in {(hl_a > hl_s).mean():.0%} of sessions; gain median {rec.gain.median():.4f}")
    print(f"chasing ratio sd(X - Kalman centre) / sd(X - constant centre) = {ratio:.2f} (pooled); by year: " +
          " ".join(f"{y % 100:02d}:{(g.X - g.centre).std() / (g.X - cons[g.index]).std():.2f}" for y, g in rec.groupby(rec.date.dt.year)))
    print(f"MCMC on the stretch converged {rec.converged.mean():.0%}; median kappa half-life {hl_s.median():.0f} vs constant-centre {np.median([np.log(2) / np.median(f.mcmc(r.M, r.at)['kappa']) for r in rec.itertuples()]):.0f}")
    # ---- primary calibration test
    rows = []
    for r in rec.iloc[::5].itertuples():
        h = min(cfg.hold, r.left - cfg.lag - cfg.buffer); j = POS[r.date]
        a, b = lvl(f, r.M, CAL[j + 1]), lvl(f, r.M, CAL[j + 1 + h]); c, s = centres(f, r)
        rows.append(dict(date=r.date, h=h, y=b - a, X=r.X, s=s, **{k: v for k, (v, _) in c.items()}, **{f"k_{k}": kk for k, (_, kk) in c.items()}))
    D = pd.DataFrame(rows).dropna(); names = ["Kalman", "constant (proposal)", "rolling median", "seasonal", "curve-implied"]
    print(f"\nPRIMARY (every 5th eligible session, {len(D)} days with every centre available; y = realised {cfg.hold}-session change, x = predicted give-back):")
    for k in names:
        x = ((1 - np.exp(-D[f"k_{k}"] * D.h)) * (D[k] - D.X)).values; b, se, n = ols_hac(x, D.y.values, 4)
        pe = {yr: ols_hac(x[g.index], D.y.values[g.index], 2)[0] for yr, g in D.groupby(D.date.dt.year) if len(g) > 12}
        print(f"  {k:20s} slope {b:+.2f} (se {se:.2f}, t {b / se:+.1f}){'  UNDERPOWERED (se > 0.3)' if se > 0.3 else ''} | predicted sd {x.std():.2f} vs realised sd {D.y.std():.2f} | "
              f"by year: " + " ".join(f"{yr % 100:02d}:{v:+.1f}" for yr, v in pe.items()))
    # ---- secondary: the stretch triggers
    tg = pd.read_csv(REPO_ROOT / "results" / "20261024_decision_anatomy" / f"triggers_{kind}.csv", parse_dates=["date"]); tg = tg[(tg.date >= "2010-01-01")]
    tr = []
    for r in tg.itertuples():
        m = rec[rec.date == r.date]
        if m.empty:
            continue
        r2 = next(m.itertuples()); h = min(cfg.hold, r2.left - cfg.lag - cfg.buffer); j = POS[r.date]; a, b = lvl(f, r2.M, CAL[j + 1]), lvl(f, r2.M, CAL[j + 1 + h])
        c, s = centres(f, r2); tr.append(dict(h=h, y=b - a, X=r2.X, s=s, **{k: v for k, (v, _) in c.items()}, **{f"k_{k}": kk for k, (_, kk) in c.items()}))
    T = pd.DataFrame(tr).dropna()
    print(f"\nSECONDARY on the {len(T)} stretch triggers 2010-17 with every centre available (slope with HC errors; AUC of stretch size for 'reversal trade wins'):")
    for k in names:
        x = ((1 - np.exp(-T[f"k_{k}"] * T.h)) * (T[k] - T.X)).values; b, se, n = ols_hac(x, T.y.values, 0)
        q = np.sign(T[k] - T.X); win = (q * T.y - cfg.cost) > 0; size = (T[k] - T.X).abs() / T.s; a = auc(size, win)
        perm = np.mean([abs(auc(size, rng.permutation(win)) - 0.5) >= abs(a - 0.5) for _ in range(1000)])
        print(f"  {k:20s} slope {b:+.2f} (se {se:.2f}) | reversal trade wins {win.mean():.0%} | AUC {a:.2f} (perm p {perm:.2f})")
