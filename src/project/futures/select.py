"""The AR(1) pre-filter: trade a butterfly only if its contract years ending <= `end` reject a random walk at p < p_max.

Statistic: pooled within-year Dickey-Fuller t,  dX_t = a_year + b X_{t-1} + e_t,  t = b / se(b).
One intercept per contract year makes even random walks look mean reverting, so the p-value is not from a table: the
fly's own nrep random-walk paths (universe.resampled) go through the same regression, p = normal tail of
(t - null mean) / null sd.  Candidates: flies with >= 3 contract years ending <= candidates_end (2010-12-31: 189 flies).
Default end = 2010-12-31 (the list traded in 2000-17); end = 2017-12-31 rescores the same 189 flies on data up to
2017 (the list traded in 2018-25).
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import norm

from . import universe as U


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


def score(code, insts, end, nrep):
    """(t, half-life in sessions, p) on the contract years ending <= end; None if fewer than 3."""
    disc = [g for g in insts if g["date"][-1] <= end]
    if len(disc) < 3:
        return None
    t, b = df_t(disc)
    key = ("ar1",) if end == U.SPLIT else ("ar1", f"2000-{end:%y}")     # the research runs' seed keys
    rng = np.random.default_rng(U.seed(code, *key))
    null = np.array([df_t([U.resampled(g, rng) for g in disc])[0] for _ in range(nrep)])
    return {"t": t, "half_life": np.log(2) / -np.log1p(b) if -1 < b < 0 else np.inf, "p": norm.cdf((t - null.mean()) / null.std())}


def _ticker(tk, end, cand_end, nrep):
    """Score the ticker's flies (liquid months fixed on contract years 2005-2017)."""
    info, px = U.contracts(tk), U.prices(tk)
    out = []
    for spec in U.flies(tk, U.liquid(info, px)):
        insts = U.instances(spec, info, px)
        if sum(g["date"][-1] <= cand_end for g in insts) < 3:
            continue
        s = score(spec.code, insts, end, nrep)
        if s:
            out.append(dict(fly=spec.code, ticker=tk, sector=U.SECTOR[tk], **s))
    return out


def select_flies(cfg, njobs=6):
    """Score every fly of the universe and write the list (column `selected`) to cfg["select"]["file"]."""
    from project.paths import ROOT
    c = cfg["select"]
    end, cand_end = pd.Timestamp(c["end"]), np.datetime64(c["candidates_end"])
    per_ticker = Parallel(n_jobs=njobs)(delayed(_ticker)(tk, end, cand_end, c["nrep"]) for tk in U.TICKERS)
    rows = [r for rs in per_ticker for r in rs]
    sel = pd.DataFrame(rows).assign(selected=lambda x: x.p < c["p_max"])
    path = ROOT / c["file"]
    path.parent.mkdir(parents=True, exist_ok=True)
    sel.to_csv(path, index=False)
    return sel


if __name__ == "__main__":       # python -m project.futures.select  (settings: configs/config.yaml, flies.select)
    from project.paths import config
    s = select_flies(config()["flies"])
    print(f"{s.selected.sum()} of {len(s)} flies selected")
