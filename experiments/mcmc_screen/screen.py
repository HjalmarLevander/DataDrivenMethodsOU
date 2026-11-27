"""Which assets is the Bertram + MCMC method actually suited to? A posterior screen over every pair of 30 liquid ETFs.

Design fixed before running. For each pair and each January 2008-2026: formation = the previous 504 sessions; hedge ratio = the
volatility-matched ratio sd(ret_a)/sd(ret_b) from the formation window, frozen (the OLS-on-log-levels ratio was shown to be
unusable, ranging -1.95 to +1.21 for SPY/TLT: see DECISIONS 2026-11-08). The verified moving-centre sampler (project.online.PathMCMC)
then gives the posterior median half-life, stationary sd s, and permanent share w of the formation spread.

The design map (DECISIONS 2026-10-25) says the method earns where the half-life is under ~20 sessions and the round-trip cost is
under ~0.3 x sqrt(2) x s. This asks which instruments the posterior puts there, and then whether that verdict predicts the next
calendar year out of sample:
  - the 5-session reversion slope minus a shuffled-increment random-walk control;
  - the net P&L of the z-rule and of the Bertram band, next-close fills, stated costs.
Run: PYTHONPATH=../../src caffeinate -i ../../.venv/bin/python screen.py      Output: out/screen.csv
"""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from project.online import LOG2, PathMCMC
from project.simtrade import Band, trade

FORM, FWD = 504, 5
BP = {**{t: 1 for t in "SPY QQQ IWM EFA EEM XLE XLF XLK XLP XLU XLV XLY XLI XLB TLT IEF GLD".split()},
      **{t: 3 for t in "VNQ SHY LQD AGG TIP HYG SLV GDX UUP FXE FXY".split()}, "DBC": 8, "USO": 3}
CLASS = {**{t: "equity" for t in "SPY QQQ IWM EFA EEM XLE XLF XLK XLP XLU XLV XLY XLI XLB VNQ".split()},
         **{t: "bond" for t in "TLT IEF SHY LQD AGG TIP HYG".split()},
         **{t: "commodity" for t in "GLD SLV DBC USO GDX".split()},
         **{t: "currency" for t in "UUP FXE FXY".split()}}
C = pd.read_csv("../negative_corr/data/close.csv", index_col=0, parse_dates=True).drop(columns=["^VIX"])
R = C.pct_change(fill_method=None)
GOOD = R.isna().mean(1) <= 0.2
C, R = C[GOOD], R[GOOD]
LC = np.log(C)
BAND = Band(1.0)


def one(a, b, Y):
    d = pd.concat([LC[a], LC[b], R[a], R[b]], axis=1, keys=["la", "lb", "ra", "rb"])
    test = np.flatnonzero(d.index.year == Y)
    if len(test) < 120 or test[0] < FORM:
        return None
    i0, i1 = test[0], test[-1] + 1
    F = d.iloc[i0 - FORM:i0]
    if F.isna().mean().max() > 0.02 or d.iloc[i0:i1].isna().mean().max() > 0.02:
        return None
    sa, sb = F.ra.std(), F.rb.std()
    beta = sa / sb                                                   # volatility-matched, causal, always positive
    s = (d.la - beta * d.lb).ffill().values[i0 - FORM:i1]
    sf, st = s[:FORM], s[FORM:]
    sd = sf.std()
    if not np.isfinite(sd) or sd <= 0:
        return None
    rng = np.random.default_rng(abs(hash((a, b, Y))) % 2 ** 32)
    th = PathMCMC(chains=16, rng=rng).run(sf, iters=1500, warmup=1000, thin=5).reshape(-1, 3)
    h, s_, q = th.T
    w = q / (s_ ** 2 * -np.expm1(-2 * LOG2 / h) + q)
    c = (BP[a] + beta * BP[b]) * 1e-4                                # round trip, both legs, in spread units
    # out of sample
    dd = np.diff(st)
    def slope(z):
        xx, yy = (z - z.mean())[:-FWD] / sd, (z[FWD:] - z[:-FWD]) / sd
        m = np.isfinite(xx) & np.isfinite(yy)
        return np.polyfit(xx[m], yy[m], 1)[0] if m.sum() > 10 and np.std(xx[m]) > 0 else np.nan
    null = np.mean([slope(np.r_[st[0], st[0] + np.cumsum(rng.permutation(dd))]) for _ in range(25)])
    n = i1 - i0
    ra, rb = np.nan_to_num(d.ra.values[i0:i1]), np.nan_to_num(d.rb.values[i0:i1])
    qa, qb = np.full(n, BP[a] * 1e-4), np.full(n, BP[b] * 1e-4)
    m60 = pd.Series(s).rolling(60).mean().values
    s60 = pd.Series(s).rolling(60).std().values
    yes = np.ones(len(s), bool)
    pz = trade(s, m60, 1.5 * s60, s60, yes, yes, c, FORM, stop_k=4.0, exit_mid=True)
    hb = s60 * np.interp(c / np.where(s60 > 0, s60, 1e-9), BAND.r, BAND.g)
    pb = trade(s, m60, hb, s60, yes, yes, c, FORM, stop_k=3.0)
    hl, ww = float(np.median(h)), float(np.median(w))
    return dict(pair=f"{a}/{b}", classes="-".join(sorted({CLASS[a], CLASS[b]})), year=Y, beta=beta, sd=sd,
                hl=hl, w=ww, p_hl20=float((h < 20).mean()), s_post=float(np.median(s_)),
                cost_ratio=c / (np.sqrt(2) * sd), in_region=bool(hl <= 20 and c / (np.sqrt(2) * sd) <= 0.3),
                slope=slope(st), null=null, z_net=float(pz[0][FORM:].sum() / (1 + beta)), z_trades=len(pz[3]),
                b_net=float(pb[0][FORM:].sum() / (1 + beta)), b_trades=len(pb[3]))


if __name__ == "__main__":
    Path("out").mkdir(exist_ok=True)
    pairs = list(combinations(sorted(C.columns), 2))
    jobs = [(a, b, Y) for a, b in pairs for Y in range(2008, 2027)]
    print(f"{len(pairs)} pairs x {len(range(2008, 2027))} years = {len(jobs)} MCMC fits", flush=True)
    res = [r for r in Parallel(n_jobs=8, verbose=1)(delayed(one)(*j) for j in jobs) if r is not None]
    D = pd.DataFrame(res)
    D.to_csv("out/screen.csv", index=False)
    print(f"wrote {len(D)} pair-years")
