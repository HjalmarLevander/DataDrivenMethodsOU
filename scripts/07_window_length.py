"""Stage 7 (extension, simulation only): how much data should the estimator use?

Rolling windows 60 / 126 / 252 / 504 / 1000 days and an expanding window, half-lives 5 / 20 / 60, two worlds:
  stable  mu = 0 forever
  jumps   mu jumps by +-2 s at random times, on average every 500 days (the oracle knows the current mu)
Prior: 'normal, wrong' from stage 6 (a realistic, misplaced prior). Max-Sharpe band, exit frozen at entry, plus a
stop 3 s-hat beyond the entry band (oracle: 3 s). Trading days 100-2000. Output: results/extension/tables/window_length.csv
"""
import importlib.util

import numpy as np
import pandas as pd

from project import paths
from project.online import GridOU

spec = importlib.util.spec_from_file_location("s6", paths.ROOT / "scripts" / "06_priors_and_trading.py")
s6 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s6)
NP, T, START, EVERY, C, LOG2, band = 150, 2000, 100, 5, s6.C, s6.LOG2, s6.band
WINDOWS = (60, 126, 252, 504, 1000, None)
rng = np.random.default_rng(2)


def simulate(hl, jumps):
    phi = np.exp(-LOG2 / hl)
    mu = np.zeros((NP, T))
    if jumps:
        hit = rng.random((NP, T)) < 1 / 500
        mu = np.cumsum(hit * rng.choice([-2.0, 2.0], (NP, T)), 1)
    x = np.empty((NP, T))
    x[:, 0] = mu[:, 0] + rng.standard_normal(NP)
    for t in range(1, T):
        x[:, t] = mu[:, t] + phi * (x[:, t - 1] - mu[:, t]) + np.sqrt(1 - phi ** 2) * rng.standard_normal(NP)
    return x, mu


def trade(x, mu, h, s):
    pos, lvl, stop, pnl = np.zeros(NP), np.zeros(NP), np.zeros(NP), np.zeros((NP, T))
    for t in range(START, T):
        pnl[:, t] = pos * (x[:, t] - x[:, t - 1])
        out = ((pos > 0) & ((x[:, t] >= lvl) | (x[:, t] <= stop))) | ((pos < 0) & ((x[:, t] <= lvl) | (x[:, t] >= stop)))
        pos = np.where(out, 0, pos); pnl[:, t] -= out * C / 2
        side = np.where(x[:, t] <= mu[:, t] - h[:, t], 1, np.where(x[:, t] >= mu[:, t] + h[:, t], -1, 0))
        enter = np.where((pos == 0) & ~out, side, 0)
        lvl = np.where(enter != 0, mu[:, t] + enter * h[:, t], lvl)
        stop = np.where(enter != 0, mu[:, t] - enter * (h[:, t] + 3 * s[:, t]), stop)
        pos = np.where(enter != 0, enter, pos); pnl[:, t] -= (enter != 0) * C / 2
    d = pnl[:, START:]
    sr = np.sqrt(252) * d.mean(1) / np.where(d.std(1) > 0, d.std(1), np.nan)
    return np.median(d.mean(1) * 252), np.nanmedian(sr), (d.mean(1) < 0).mean()


def run(hl, jumps):
    x, mu_true = simulate(hl, jumps)
    k = LOG2 / hl
    sg = np.sqrt(2 * k)
    lp, m0, tau = s6.priors(k, sg)["normal, wrong"]
    ones = np.ones((NP, T))
    r, sr, lose = trade(x, mu_true, band(1.0) * ones, ones)
    rows = [dict(half_life=hl, world="jumps" if jumps else "stable", window="oracle", return_per_year_s=r,
                 sharpe=sr, share_losing=lose)]
    for w in WINDOWS:
        g = GridOU(NP, np.geomspace(1, 2000, 60), sg * np.geomspace(.2, 5, 60), lp, m0, tau)
        mu, h, s = np.zeros((NP, T)), np.full((NP, T), np.inf), np.ones((NP, T))
        for t in range(1, T):
            if t >= 10 and t % EVERY == 0:
                _, sh, m = g.estimates()
                mu[:, t:], h[:, t:], s[:, t:] = m[:, None], band(sh)[:, None], sh[:, None]
            g.add(x[:, t - 1], x[:, t])
            if w and t > w:
                g.drop(x[:, t - w - 1], x[:, t - w])
        r, sr, lose = trade(x, mu, h, s)
        rows.append(dict(half_life=hl, world="jumps" if jumps else "stable", window=w or "expanding",
                         return_per_year_s=r, sharpe=sr, share_losing=lose))
    return rows


if __name__ == "__main__":
    paths.ensure()
    D = pd.DataFrame([r for j in (False, True) for hl in (5, 20, 60) for r in run(hl, j)])
    D.round(3).to_csv(paths.EXT_T / "window_length.csv", index=False)
    print(D.pivot_table(index=["world", "half_life"], columns="window", values="sharpe", sort=False).round(2).to_string())
    print()
    print(D.pivot_table(index=["world", "half_life"], columns="window", values="share_losing", sort=False).round(2).to_string())
