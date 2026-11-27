"""The AR(1) pre-filter: trade a butterfly only if its contract years ending <= SPLIT reject a random walk at p < P_MAX.

Statistic: pooled within-year Dickey-Fuller t,  dX_t = a_year + b X_{t-1} + e_t,  t = b / se(b).
One intercept per contract year makes even random walks look mean reverting, so the p-value is not from a table: the
fly's own NREP random-walk paths (universe.resampled) go through the same regression, p = normal tail of
(t - null mean) / null sd.
"""
import numpy as np
import pandas as pd
from scipy.stats import norm

from .universe import SPLIT, resampled, seed

P_MAX, NREP = 1e-3, 200


def df_t(insts):
    X, Y, G = [], [], []
    for j, g in enumerate(insts):
        y = g["y1"] - g["y2"]
        X.append(y[:-1]), Y.append(np.diff(y)), G.append(np.full(len(y) - 1, j))
    x, dy, grp = map(np.concatenate, (X, Y, G))
    xm = x - pd.Series(x).groupby(grp).transform("mean").to_numpy()
    ym = dy - pd.Series(dy).groupby(grp).transform("mean").to_numpy()
    b = (xm @ ym) / (xm @ xm)
    e = ym - b * xm
    return b / np.sqrt(e @ e / (len(e) - len(insts) - 1) / (xm @ xm)), b


def score(code, insts):
    """(t, half-life in sessions, p) on the pre-SPLIT contract years; None if fewer than 3."""
    disc = [g for g in insts if g["date"][-1] <= SPLIT]
    if len(disc) < 3:
        return None
    t, b = df_t(disc)
    rng = np.random.default_rng(seed(code, "ar1"))
    null = np.array([df_t([resampled(g, rng) for g in disc])[0] for _ in range(NREP)])
    return dict(t=t, half_life=np.log(2) / -np.log1p(b) if -1 < b < 0 else np.inf, p=norm.cdf((t - null.mean()) / null.std()))
