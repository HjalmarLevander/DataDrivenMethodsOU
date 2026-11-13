"""EDA 1: which pairs behave like an OU out of sample, and does looking like an OU beforehand predict the profit?

Walk-forward, every pair, every calendar year Y: hedge ratio from the 504 sessions before Y (OLS of log prices), frozen
during Y. Formation diagnostics on those 504 sessions: AR(1) half-life, variance ratio VR(10), and the verified moving-centre
MCMC (online.PathMCMC): posterior median half-life, permanent share w, P(half-life < 20). Out of sample (year Y): slope of the
next-5-session change on the deviation from the formation mean (in formation sds; an OU gives about -(1 - 2^(-5/h))), VR(10),
and two trading rules on the frozen spread, net of the stated costs, fills at the next close (src/project/simtrade.trade):
  z60      centre and sd from the last 60 sessions, enter at |z| >= 1.5, exit at the centre, stop at 4.5 sd (like the Kalman book)
  bertram  constant-centre posterior on the last 504 sessions (OnlineOU), Bertram's max-Sharpe band for the pair's cost, stop 3 s
Run from this folder with the DataDrivenMethodsOU venv:  PYTHONPATH=../../src ../../.venv/bin/python eda.py
Output: out/pair_years.csv, out/daily_pnl.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from project.online import LOG2, PathMCMC
from project.simtrade import Band, trade, window_estimates
from universe import PAIRS, SPREAD_BP

FORM, FWD = 504, 5
LP = np.log(pd.read_csv("data/close.csv", index_col=0, parse_dates=True))
BAND = Band(1.0)                                         # h = s g(c / s): one table serves every cost


def ar1_half_life(s):
    d, lag = np.diff(s), s[:-1] - s[:-1].mean()
    b = (lag @ d) / (lag @ lag)
    return LOG2 / -np.log1p(b) if -1 < b < 0 else np.inf


def vr(s, k=10):
    d = np.diff(s)
    return np.var(s[k:] - s[:-k]) / (k * np.var(d))


def pair_year(y, x, tier, Y):
    s = LP[[y, x]].dropna()
    test = np.flatnonzero(s.index.year == Y)
    if len(test) < 120 or test[0] < FORM:
        return None
    i0, i1 = test[0], test[-1] + 1
    F, A = s.iloc[i0 - FORM:i0], s.iloc[i0 - FORM:i1]
    beta = np.polyfit(F[x].values, F[y].values, 1)[0]
    sp = (A[y] - beta * A[x]).values                     # formation + test, frozen hedge ratio
    sf = sp[:FORM]
    m, sd = sf.mean(), sf.std()
    rng = np.random.default_rng(hash((y, x, Y)) % 2 ** 32)
    th = PathMCMC(chains=16, rng=rng).run(sf, iters=3000, warmup=1500, thin=5).reshape(-1, 3)
    h, s_, q = th.T
    w = q / (s_ ** 2 * -np.expm1(-2 * LOG2 / h) + q)
    c = (SPREAD_BP[y] + abs(beta) * SPREAD_BP[x]) * 1e-4
    # out of sample: does a deviation from the formation centre come back?
    st = sp[FORM:]
    z = (st - m) / sd
    fwd = (st[FWD:] - st[:-FWD]) / sd
    slope = np.polyfit(z[:-FWD], fwd, 1)[0]
    # trading rules on the whole series (rolling windows look back into the formation years, never forward)
    T = len(sp)
    rm = pd.Series(sp).rolling(60).mean().values
    rs = pd.Series(sp).rolling(60).std().values
    yes = np.ones(T, bool)
    out = dict(pair=f"{y}/{x}", tier=tier, year=Y, beta=beta, cost=c, cost_over_sd=c / sd, form_ar1_hl=ar1_half_life(sf),
               form_vr10=vr(sf), form_mcmc_hl=np.median(h), form_w=np.median(w), form_p_hl20=(h < 20).mean(),
               oos_slope5=slope, oos_vr10=vr(st), oos_ar1_hl=ar1_half_life(st), oos_drift_sd=(st[-1] - st[0]) / sd)
    pnls = {}
    pnl, _, _, net = trade(sp, rm, 1.5 * rs, rs, yes, yes, c, FORM, stop_k=3.0, exit_mid=True)
    pnls["z60"] = pnl[FORM:]
    out.update(z60_net=pnl[FORM:].sum(), z60_trades=len(net), z60_hit=(net > 0).mean() if len(net) else np.nan)
    wm, ws, _ = window_estimates(sp, FORM, FORM, rng)
    pnl, _, _, net = trade(sp, wm, ws * np.interp(c / ws, BAND.r, BAND.g), ws, yes, yes, c, FORM, stop_k=3.0)
    pnls["bertram"] = pnl[FORM:]
    out.update(bertram_net=pnl[FORM:].sum(), bertram_trades=len(net), bertram_hit=(net > 0).mean() if len(net) else np.nan)
    gross = 1 + abs(beta)                                # P&L per unit of gross notional
    daily = pd.DataFrame({k: v / gross for k, v in pnls.items()}, index=A.index[FORM:]).assign(pair=f"{y}/{x}", tier=tier)
    return out, daily


if __name__ == "__main__":
    Path("out").mkdir(exist_ok=True)
    jobs = [(y, x, t, Y) for y, x, t in PAIRS for Y in range(2006, 2027)]
    res = [r for r in Parallel(n_jobs=8)(delayed(pair_year)(*j) for j in jobs) if r is not None]
    pd.DataFrame([r[0] for r in res]).to_csv("out/pair_years.csv", index=False)
    pd.concat([r[1] for r in res]).to_csv("out/daily_pnl.csv")
    print(f"{len(res)} pair-years written")
