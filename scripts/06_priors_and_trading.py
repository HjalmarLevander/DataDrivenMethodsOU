"""Stage 6 (extension, simulation only): normal priors on kappa and sigma, then trade the max-Sharpe band.

OU dX = kappa (mu - X) dt + sigma dW, one observation per day, true s = 1, mu = 0, half-lives 5 / 20 / 60.
Priors (independent): flat           log-uniform kappa and sigma, mu ~ N(0, 100^2)
                      normal, right  kappa ~ N(k, (k/2)^2), sigma ~ N(sig, (sig/2)^2), mu ~ N(0, 1)
                      normal, wrong  kappa ~ N(2k, (k)^2),  sigma ~ N(1.5 sig, (.75 sig)^2), mu ~ N(1, 1)
Estimates: posterior median half-life and s, posterior mean mu, from data up to yesterday.
Trading from day 100: Bertram's max-Sharpe symmetric band h (c = 0.1, rf = 0.1, both in s units) around mu. Long when
x <= mu - h, short when x >= mu + h; the exit (opposite band) is frozen at entry. Fill at the close, c/2 per fill.
The oracle trades the same rule with the true parameters.
"""
import numpy as np
import pandas as pd
from scipy.stats import norm

from project import models as M
from project import paths
from project.online import GridOU

NP, T, START, EVERY, C, RF, LOG2 = 200, 2000, 100, 5, 0.1, 0.1, np.log(2)
HL_GRID = np.geomspace(1, 2000, 80)
rng = np.random.default_rng(1)

# max-Sharpe half-width in units of s depends only on c / s (rf / c fixed); kappa drops out of the argmax
_x = np.geomspace(0.005, 5, 200)
_g = np.array([-M.optimal_sharpe_entry(x, x * RF / C, LOG2 / 20, np.sqrt(2 * LOG2 / 20)) for x in _x])
band = lambda s: s * np.interp(C / s, _x, _g)


def priors(k, sg):
    tn = lambda v, m, sd: norm.logpdf(v, m, sd)              # truncation at 0 only rescales: the grid is positive
    return {"flat": (lambda kk, ss: 0 * kk, 0.0, 100.0),
            "normal, right": (lambda kk, ss: tn(kk, k, k / 2) + tn(ss, sg, sg / 2), 0.0, 1.0),
            "normal, wrong": (lambda kk, ss: tn(kk, 2 * k, k) + tn(ss, 1.5 * sg, .75 * sg), 1.0, 1.0)}


def simulate(hl):
    phi = np.exp(-LOG2 / hl)
    x = np.empty((NP, T))
    x[:, 0] = rng.standard_normal(NP)
    for t in range(1, T):
        x[:, t] = phi * x[:, t - 1] + np.sqrt(1 - phi ** 2) * rng.standard_normal(NP)
    return x


def trade(x, mu, h):
    """mu, h: (paths, days) estimates known at the start of each day. Returns daily P&L (paths, days)."""
    pos, lvl, pnl = np.zeros(NP), np.zeros(NP), np.zeros((NP, T))
    for t in range(START, T):
        pnl[:, t] = pos * (x[:, t] - x[:, t - 1])
        exit_ = ((pos > 0) & (x[:, t] >= lvl)) | ((pos < 0) & (x[:, t] <= lvl))
        pos = np.where(exit_, 0, pos); pnl[:, t] -= exit_ * C / 2
        enter = np.where(pos == 0, np.where(x[:, t] <= mu[:, t] - h[:, t], 1, np.where(x[:, t] >= mu[:, t] + h[:, t], -1, 0)), 0)
        enter = np.where(exit_, 0, enter)                          # no re-entry on an exit day
        lvl = np.where(enter != 0, mu[:, t] + enter * h[:, t], lvl)
        pos = np.where(enter != 0, enter, pos); pnl[:, t] -= (enter != 0) * C / 2
    return pnl


def perf(pnl, name, hl):
    d = pnl[:, START:]
    ann = d.mean(1) * 252
    sr = np.sqrt(252) * d.mean(1) / np.where(d.std(1) > 0, d.std(1), np.nan)
    return dict(half_life=hl, policy=name, return_per_year_s=np.median(ann), sharpe_median=np.nanmedian(sr),
                sharpe_pooled=np.sqrt(252) * d.mean() / d.std(), share_paths_losing=(ann < 0).mean())


def settle(t, ok):
    bad = ~ok
    last = len(t) - 1 - np.argmax(bad[::-1], 0)
    return np.where(~bad.any(0), t[0], np.where(bad[-1], np.inf, t[np.minimum(last + 1, len(t) - 1)]))


def run(hl):
    x, k = simulate(hl), LOG2 / hl
    sg = np.sqrt(2 * k)                                             # s = 1
    est_rows, perf_rows = [], [perf(trade(x, np.zeros((NP, T)), np.full((NP, T), band(1.0))), "oracle", hl)]
    for name, (lp, m0, tau) in priors(k, sg).items():
        g = GridOU(NP, HL_GRID, sg * np.geomspace(.2, 5, 80), lp, m0, tau)
        mu, h = np.zeros((NP, T)), np.full((NP, T), np.inf)       # no trading until the first fit
        ts, hls, mus = [], [], []
        for t in range(1, T):
            if t >= 10 and t % EVERY == 0:                         # fit on data through t - 1, use from day t
                hh, s, m = g.estimates()
                ts.append(t); hls.append(hh); mus.append(m)
                mu[:, t:], h[:, t:] = m[:, None], band(s)[:, None]
            g.add(x[:, t - 1], x[:, t])
        ts, hls, mus = np.array(ts), np.array(hls), np.array(mus)
        sm, sh = settle(ts, np.abs(mus) <= .5), settle(ts, np.abs(hls / hl - 1) <= .25)
        est_rows.append(dict(half_life=hl, prior=name, mu_within_half_s_days=np.median(sm),
                             hl_within_25pct_days=np.median(sh), hl_never_settled=np.isinf(sh).mean(),
                             hl_median_day100=np.median(hls[ts == 100]), hl_median_day2000=np.median(hls[-1])))
        perf_rows.append(perf(trade(x, mu, h), name, hl))
    return est_rows, perf_rows


if __name__ == "__main__":
    paths.ensure()
    out = [run(hl) for hl in (5, 20, 60)]
    E = pd.DataFrame([r for e, _ in out for r in e])
    Pf = pd.DataFrame([r for _, p in out for r in p])
    E.round(3).to_csv(paths.EXT_T / "priors_estimation.csv", index=False)
    Pf.round(3).to_csv(paths.EXT_T / "priors_trading.csv", index=False)
    print("Estimation (days of data)\n", E.round(2).to_string(index=False))
    print("\nTrading days 100-2000, max-Sharpe band, c = 0.1 s\n", Pf.round(3).to_string(index=False))
