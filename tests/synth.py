"""Synthetic fly-years in the engine's input format (universe.load), so the engine tests need no market data."""
import copy

import numpy as np

from project.futures.mcmc import vsums
from project.models import simulate_ou
from project.paths import config


def cfg(**margin):
    c = copy.deepcopy(config()["flies"])
    c["margin"].update(margin)
    return c


def fly(i, x, n_prev=300, pv=1000.0, level=200.0, scan=0.5, seed=0):
    """One fly-year of X = y1 - y2 = x (y2 held at `level`), CL tick size, deep volume; prior from a simulated earlier year."""
    n = len(x)
    prev = simulate_ou(n_prev, np.log(2) / 10, 1.0, np.random.default_rng(seed + 1000 + i))
    W, N, L = vsums(prev)
    f = min(1.0, 250 / N)
    dates = np.arange(np.datetime64("2012-01-02"), np.datetime64("2012-01-02") + np.timedelta64(n, "D")).astype("datetime64[ns]")
    return {"year": 2012, "date": dates, "y1": level + np.asarray(x, float), "y2": np.full(n, level), "dte": np.arange(-n - 1, -1),
                "ok": np.ones(n, bool), "fly": f"CL[F{i}][G0][H0]", "tk": "CL", "pv": pv, "prior": (W * f, N * f, L * f),
                "seed": seed + i, "vol": np.full((n, 3), 1e4), "scan": np.full(n, scan)}


def window(G):
    return G[0]["date"][0] - np.timedelta64(1, "D"), G[0]["date"][-1]
