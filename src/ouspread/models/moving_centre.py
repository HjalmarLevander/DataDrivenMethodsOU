"""Posterior for an OU stretch around a drifting centre (DECISIONS 2026-10-24, simulation pre-registration; math page linked there).

    centre   mu_t  = mu_{t-1} + w,             w   ~ N(0, tau^2 gap),   tau = r s / sqrt(252)
    stretch  chi_t = phi chi_{t-1} + eta,      eta ~ N(0, s^2 (1 - phi^2)) = N(0, sigma_d^2),   phi = e^{-kappa gap}
    observed X_t   = mu_t + chi_t

r is how far, in stretch sds, the centre wanders in a year; r = 0 is the proposal's constant centre, integrated out under a flat prior.
Two facts make this cheap and exact. (1) Given (h, r) every variance in the model is proportional to sigma_d^2, so one Kalman pass at unit
scale gives the likelihood for every sigma_d: loglik = -1/2 [n log(2 pi sigma_d^2) + sum log S~ + q / sigma_d^2], q = sum v^2 / S~; sigma_d is
then integrated by Laplace (its posterior sd is ~1/sqrt(2n)). (2) The centre starts diffuse, which is exact: after the first observation
the state is mu = X_0 - chi, chi ~ N(0, s^2), and the first observation carries no information about the parameters.
So the posterior over (log h, r) is a 2-D grid of Kalman passes; `mh` samples the same posterior and is checked against it in the tests.
"""
from __future__ import annotations

import numpy as np
from numba import njit

LOG2, LOGH = np.log(2.0), np.linspace(0.0, np.log(2000.0), 61)
RGRID = np.arange(0.0, 4.0001, 0.125)


@njit(cache=True)
def kf(x, gap, kappa, r):
    """Unit-scale (sigma_d = 1) Kalman pass. Returns q, sum log S~, n, and the last filtered (mu mean, var mu, cov, var chi)."""
    phi1 = np.exp(-kappa); s2 = 1.0 / (1.0 - phi1 * phi1); t2 = r * r * s2 / 252.0
    m0, m1, a, b, c = x[0], 0.0, s2, -s2, s2                      # diffuse centre after X_0: mu = X_0 - chi
    q = 0.0; L = 0.0
    for t in range(1, len(x)):
        g = gap[t]; phi = np.exp(-kappa * g)
        m1 = phi * m1; a = a + t2 * g; b = phi * b; c = phi * phi * c + s2 * (1.0 - phi * phi)
        u = a + b; w = b + c; S = u + w; v = x[t] - m0 - m1
        m0 += u * v / S; m1 += w * v / S
        a, b, c = a - u * u / S, b - u * w / S, c - w * w / S
        q += v * v / S; L += np.log(S)
    return q, L, float(len(x) - 1), m0, a, b, c


@njit(cache=True)
def _grid(x, gap, logh, rg):
    out = np.empty((len(logh), len(rg), 7))
    for i in range(len(logh)):
        for j in range(len(rg)):
            res = kf(x, gap, LOG2 / np.exp(logh[i]), rg[j])
            for m in range(7):
                out[i, j, m] = res[m]
    return out


def _logs(logh, log_sd):
    """log s from log sigma_d at half-life h (a unit-Jacobian shear at fixed h, as in metropolis.py)."""
    return log_sd - 0.5 * np.log(-np.expm1(-2 * LOG2 / np.exp(logh)))


def posterior(x, gap=None, s_dev=1.0, rg=RGRID, logh=LOGH):
    """Grid posterior. Returns dict: w (h x r cell weights), logh, r, log sigma_d mode and sd per cell, and the filtered centre moments
    per cell in data units. rg=[0] gives the proposal's constant-centre posterior."""
    x = np.asarray(x, float); gap = np.ones(len(x)) if gap is None else np.asarray(gap, float)
    k = _grid(x, gap, logh, np.asarray(rg, float)); q, L, n = k[..., 0], k[..., 1], k[..., 2]
    lsd = 0.5 * np.log(q / n); H = logh[:, None] + 0 * lsd; ls = _logs(H, lsd)
    lp = -0.5 * n * np.log(q / n) - 0.5 * L - 0.5 * ((ls - np.log(s_dev)) / 1.5) ** 2 - 0.5 * np.asarray(rg) ** 2   # Laplace in sigma_d; HalfNormal(1) on r
    tw = np.ones(len(rg)) if len(rg) == 1 else np.r_[0.5, np.ones(len(rg) - 2), 0.5]   # trapezoid on r (uniform grids only)
    w = np.exp(lp - lp.max()) * tw; w /= w.sum()
    sd2 = q / n                                                                 # sigma_d^2 at the mode rescales the unit-scale moments
    return dict(w=w, logh=logh, r=np.asarray(rg, float), lsd=lsd, lsd_sd=1 / np.sqrt(2 * n), mu=k[..., 3], vmu=k[..., 4] * sd2,
                cov=k[..., 5] * sd2, vchi=k[..., 6] * sd2, x_last=x[-1])


def draws(post, n, rng):
    """n joint draws of (kappa, s, tau, mu_T) from a grid posterior; the cell's log h jittered within the cell."""
    w = post["w"]; i, j = np.unravel_index(rng.choice(w.size, n, p=w.ravel()), w.shape)
    dh = post["logh"][1] - post["logh"][0]
    lh = np.clip(post["logh"][i] + dh * (rng.random(n) - 0.5), post["logh"][0], post["logh"][-1])
    lsd = post["lsd"][i, j] + post["lsd_sd"][i, j] * rng.standard_normal(n)
    s = np.exp(_logs(lh, lsd)); r = post["r"][j]
    mu = post["mu"][i, j] + np.sqrt(post["vmu"][i, j] * np.exp(2 * (lsd - post["lsd"][i, j]))) * rng.standard_normal(n)
    return LOG2 / np.exp(lh), s, r * s / np.sqrt(252.0), mu


def loglik(x, gap, logh, log_sd, r):
    q, L, n, *_ = kf(x, gap, LOG2 / np.exp(logh), r)
    return -0.5 * (n * np.log(2 * np.pi) + 2 * n * log_sd + L + q * np.exp(-2 * log_sd))


def mh(x, gap=None, s_dev=1.0, iters=6000, warm=2000, rng=None):
    """Random-walk Metropolis on (log h, log sigma_d, r) for the same posterior as `posterior` (r reflected at 0)."""
    x = np.asarray(x, float); gap = np.ones(len(x)) if gap is None else np.asarray(gap, float); rng = rng or np.random.default_rng()
    def lp(z):
        if not (LOGH[0] <= z[0] <= LOGH[-1]):
            return -np.inf
        return loglik(x, gap, *z) - 0.5 * ((_logs(z[0], z[1]) - np.log(s_dev)) / 1.5) ** 2 - 0.5 * z[2] ** 2
    z = np.array([np.log(40.0), np.log(np.std(np.diff(x))), 0.5]); cur, step, out = lp(z), np.array([0.3, 0.03, 0.3]), []
    for it in range(warm + iters):
        p = z + step * rng.standard_normal(3); p[2] = abs(p[2]); new = lp(p)
        if np.log(rng.random()) < new - cur:
            z, cur = p, new
        if it >= warm:
            out.append(z.copy())
    return np.array(out)
