"""One-bundle trading engine and the estimators that feed it, shared by the simulation studies (scripts 10-12) and the
development-data backtest (script 13).

A policy is a set of daily arrays known at the close of day t: centre mu[t], band half-width h[t], scale s[t] (for the stop),
and gates gl[t] / gs[t] (may we go long / short today). `trade` turns them into daily P&L.
"""
import numpy as np
from numba import njit
from scipy.stats import norm

from project import models as M
from project.online import OnlineOU, PathMCMC

LOG2 = np.log(2)


class Band:
    """Half-width of Bertram's symmetric band for round-trip cost c, h = s g(c / s): kappa drops out of the argmax.
    kind "sharpe": maximum Sharpe ratio (eq. 16) with rf = c;  "return": maximum expected return (eq. 13)."""

    def __init__(self, c, kind="sharpe"):
        k = LOG2 / 20
        f = (lambda r: -M.optimal_sharpe_entry(r, r, k, np.sqrt(2 * k))) if kind == "sharpe" else (lambda r: float(M.m_star(1.0, r)))
        self.c, self.r = c, np.geomspace(1e-3, 10, 300)
        self.g = np.array([f(r) for r in self.r])

    def __call__(self, s):
        s = np.asarray(s, float)
        return s * np.interp(self.c / s, self.r, self.g)


@njit(cache=True)
def trade(x, mu, h, s, gl, gs, c, start, delay=1, cap=10 ** 9, stop_k=3.0, exit_mid=False, moving=False, last=-1):
    """Daily P&L of one bundle. At the close of day t: if flat, go long when x <= mu - h (and gl), short when x >= mu + h (and gs);
    if holding, exit at the target (the opposite band, or the centre if exit_mid; frozen at entry unless moving), at the stop
    (stop_k s beyond the entry band, frozen) or after cap days. Orders fill at the close `delay` days later (0 = the same close),
    costing c / 2 each. Returns P&L per day and the completed trades (entry day, exit day, net)."""
    T = x.shape[0]
    pnl = np.zeros(T)
    ent, ext, net = np.zeros(T, np.int64), np.zeros(T, np.int64), np.zeros(T)
    pos, want, due, held, n = 0, 0, -1, 0, 0
    tgt = stp = px = 0.0
    for t in range(start, T):
        pnl[t] = pos * (x[t] - x[t - 1])
        if t == last:                                            # forced exit at the contract's last tradable close
            if pos != 0:                                         # (no entry can be pending: entries stop delay days earlier)
                pnl[t] -= c / 2 * abs(pos)
                ext[n], net[n] = t, pos * (x[t] - px) - c
                n += 1
            break
        for phase in range(2):
            if due == t:                                         # fill an order placed `delay` closes ago (or just now)
                pnl[t] -= c / 2 * abs(want - pos)
                if want != 0:
                    ent[n], px = t, x[t]
                else:
                    ext[n], net[n] = t, pos * (x[t] - px) - c
                    n += 1
                pos, due, held = want, -1, 0
                break
            if phase == 1:
                break
            if pos != 0:
                held += 1
                lvl = (mu[t] + (0.0 if exit_mid else pos * h[t])) if moving else tgt
                if (pos > 0 and (x[t] >= lvl or x[t] <= stp)) or (pos < 0 and (x[t] <= lvl or x[t] >= stp)) or held >= cap:
                    want, due = 0, t + delay
            elif last < 0 or t + delay < last:
                side = 1 if (x[t] <= mu[t] - h[t] and gl[t]) else (-1 if (x[t] >= mu[t] + h[t] and gs[t]) else 0)
                if side != 0:
                    want, due = side, t + delay
                    tgt = mu[t] + (0.0 if exit_mid else side * h[t])
                    stp = mu[t] - side * (h[t] + stop_k * s[t])
    return pnl, ent[:n], ext[:n], net[:n]


def run_policy(x, pol, c, start, **kw):
    """pol: dict of daily arrays mu, h, s and optional gl, gs (default: always allowed)."""
    T = len(x)
    yes = np.ones(T, np.bool_)
    return trade(x, pol["mu"], pol["h"], pol["s"], pol.get("gl", yes), pol.get("gs", yes), c, start, **kw)


def window_estimates(x, W, start, rng, nd=200):
    """Constant-centre posterior on the trailing W days (OnlineOU, conjugate, exact draws), every day from start - 1:
    posterior medians of the centre and s (NaN when under half the draws revert: then no entry) and P(half-life > 60)."""
    T = len(x)
    mu, s, slow = np.full(T, np.nan), np.full(T, np.nan), np.full(T, np.nan)
    est = OnlineOU(1)
    for t in range(1, T):
        est.add(x[t - 1:t], x[t:t + 1])
        if t - W >= 1:
            est.drop(x[t - W - 1:t - W], x[t - W:t - W + 1])
        if t >= start - 1:
            k, sd, m = (a[0] for a in est.draws(nd, rng))
            ok = np.isfinite(k)
            slow[t] = 1 - (ok & (LOG2 / np.where(ok, k, 1.0) <= 60)).mean()
            if ok.mean() >= 0.5:
                mu[t], s[t] = np.median(m[ok]), np.median(sd[ok])
    return mu, s, slow


def zscore_estimates(x, W):
    """Rolling mean and sd of the last W days (the z-rule's centre and scale)."""
    c = np.cumsum(np.r_[0, x]); c2 = np.cumsum(np.r_[0, x * x])
    mu, s = np.full(len(x), np.nan), np.full(len(x), np.nan)
    m = (c[W:] - c[:-W]) / W
    mu[W - 1:], s[W - 1:] = m, np.sqrt(np.maximum((c2[W:] - c2[:-W]) / W - m * m, 0))
    return mu, s


def path_estimates(x, W, start, rng, refit=20, nd=100):
    """Moving-centre posterior (PathMCMC) on the trailing W days: theta refit every `refit` days (warm-started), today's
    centre filtered every day given each of nd theta draws. Returns m, v (days, nd): mean and variance of today's centre per
    draw, and sd (days, nd): the s of each draw. Rows before start are NaN."""
    T = len(x)
    m, v, sd = (np.full((T, nd), np.nan) for _ in range(3))
    S = PathMCMC(chains=16, rng=rng)
    for t in range(start - 1, T):
        xw = x[max(0, t - W + 1):t + 1]                          # shorter at the start of a contract's history
        if (t - start + 1) % refit == 0:
            first = S.u is None
            th = S.run(xw, iters=2000 if first else 1000, warmup=2000 if first else 200, thin=10).reshape(-1, 3)
            th = th[np.linspace(0, len(th) - 1, nd).astype(int)]
        m[t], v[t] = S.centre(xw, th)
        sd[t] = th[:, 1]
    return m, v, sd


def path_policies(x, m, v, sd, band, p0s=(0.8, 0.9)):
    """Plug-in (posterior mean centre, median s) and gates: the plug-in signal AND posterior P(beyond the band) >= p0, where the
    probability integrates the centre's uncertainty and each draw's own band."""
    mu, s = m.mean(1), np.median(sd, 1)
    h = band(s)
    hk = band(sd)
    sv = np.sqrt(v)
    pl = norm.cdf((m - x[:, None] - hk) / sv).mean(1)
    ps = norm.cdf((x[:, None] - m - hk) / sv).mean(1)
    out = {"PathMCMC plug-in": dict(mu=mu, h=h, s=s)}
    for p0 in p0s:
        out[f"PathMCMC gate {p0}"] = dict(mu=mu, h=h, s=s, gl=np.nan_to_num(pl) >= p0, gs=np.nan_to_num(ps) >= p0)
    return out


def stats(pnl, start, trades):
    """Per-path summary: P&L per year, annualised Sharpe of daily P&L (flat days included), trades per year, max drawdown."""
    d = pnl[start:]
    years = len(d) / 252
    sd = d.std() * np.sqrt(252)
    eq = np.cumsum(d)
    return dict(pnl_per_year=d.sum() / years, sharpe=d.mean() * 252 / sd if sd > 0 else np.nan, trades_per_year=trades / years,
                max_drawdown=float((np.maximum.accumulate(np.r_[0, eq]) - np.r_[0, eq]).max()), ann_sd=sd)
