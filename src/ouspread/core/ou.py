"""Ornstein-Uhlenbeck spread dynamics.

Model (continuous time, zero mean):   dX_t = -kappa X_t dt + sigma dW_t
Observed daily, so the exact discretisation is an AR(1):

    X_{t+1} = phi X_t + eps,   phi = exp(-kappa dt),   eps ~ N(0, s^2 (1 - phi^2))

with stationary standard deviation  s = sigma / sqrt(2 kappa).

Throughout this package the parameterisation is (kappa, s), NOT (kappa, sigma).
That is deliberate: the Bertram entry threshold depends on (kappa, sigma) only
through s (see core.bertram and docs/derivation_m_star.md), so (kappa, s)
separates "where to trade" from "how fast you get paid".

Time unit is one trading day (dt = 1).
"""
from __future__ import annotations

import numpy as np

__all__ = [
    "half_life", "kappa_from_half_life", "phi_from_kappa", "sigma_from_s",
    "simulate_ou", "simulate_ou_tv", "ar1_sufficient_stats", "decay_weights", "gap_stats", "ou_loglik",
]


def half_life(kappa: float | np.ndarray) -> float | np.ndarray:
    """Days for a deviation to decay by half."""
    return np.log(2.0) / kappa


def kappa_from_half_life(h: float | np.ndarray) -> float | np.ndarray:
    return np.log(2.0) / h


def phi_from_kappa(kappa: float | np.ndarray, dt: float = 1.0) -> float | np.ndarray:
    """AR(1) coefficient of the exact discretisation."""
    return np.exp(-kappa * dt)


def sigma_from_s(s: float | np.ndarray, kappa: float | np.ndarray) -> float | np.ndarray:
    """Recover the diffusion coefficient from the stationary sd."""
    return s * np.sqrt(2.0 * kappa)


def simulate_ou(n: int, kappa: float, s: float, rng: np.random.Generator,
                burn: int = 600) -> np.ndarray:
    """One OU path of length `n`, started from the stationary distribution.

    `burn` extra steps are discarded so the returned path is stationary even if
    the initial draw is unlucky.
    """
    phi = phi_from_kappa(kappa)
    sd = s * np.sqrt(1.0 - phi ** 2)
    x = np.empty(n + burn)
    x[0] = rng.normal(0.0, s)
    e = rng.normal(0.0, sd, n + burn)
    for t in range(1, n + burn):
        x[t] = phi * x[t - 1] + e[t]
    return x[burn:]


def simulate_ou_tv(kappa: np.ndarray, s: np.ndarray,
                   rng: np.random.Generator) -> np.ndarray:
    """OU path with time-varying parameters; `kappa` and `s` are per-step arrays.

    This is the generator the particle-filter and regime-break scenarios need:
    a rolling-window estimator is correctly specified only when kappa and s are
    constant, so a fair comparison has to include paths where they are not.
    """
    kappa = np.asarray(kappa, float)
    s = np.asarray(s, float)
    if kappa.shape != s.shape:
        raise ValueError("kappa and s must have the same length")
    n = kappa.size
    phi = phi_from_kappa(kappa)
    y = np.empty(n)
    y[0] = rng.normal(0.0, s[0])
    for t in range(1, n):
        y[t] = phi[t] * y[t - 1] + rng.normal(0.0, s[t] * np.sqrt(1.0 - phi[t] ** 2))
    return y


def ar1_sufficient_stats(y: np.ndarray, w: np.ndarray | None = None) -> dict:
    """Weighted sufficient statistics for the AR(1) likelihood.

    Every likelihood-based estimator in this package (MLE, MCMC, the grid
    posterior) can be written in terms of these four numbers, so compute them
    once rather than looping over the data in each estimator.
    """
    a, b = y[:-1], y[1:]
    if w is None:
        w = np.ones(a.size)
    return {
        "W": float(w.sum()),
        "Sxx": float((w * a * a).sum()),
        "Sxz": float((w * a * b).sum()),
        "Szz": float((w * b * b).sum()),
    }


def gap_stats(y: np.ndarray, gaps: np.ndarray | None = None, w: np.ndarray | None = None) -> dict:
    """Sufficient statistics of the OU transition likelihood with an unknown centre, grouped by session gap.

    `gaps[i]` is the number of sessions between y[i-1] and y[i] (gaps[0] ignored). Returns {gap: (n, Sa, Sb, Saa, Sbb, Sab)}
    over pairs (a, b) = (y[i-1], y[i]) with that gap, so the likelihood costs O(number of distinct gaps), not O(n).
    Statistics are taken about y[0] to keep the sums well conditioned; `ou_loglik` undoes the shift.
    `w[i]` weights the transition into y[i] (w[0]: the first observation); weighted sums give sum_i w_i log p(y_i | y_i-1).
    """
    y = np.asarray(y, float); z = y - y[0]
    g = np.ones(len(y), int) if gaps is None else np.asarray(gaps, int)
    w = np.ones(len(y)) if w is None else np.asarray(w, float); out = {}
    for d in np.unique(g[1:]):
        k = np.flatnonzero(g[1:] == d) + 1; a, b, v = z[k - 1], z[k], w[k]
        out[int(d)] = (v.sum(), v @ a, v @ b, v @ (a * a), v @ (b * b), v @ (a * b))
    return {"by_gap": out, "shift": float(y[0]), "w0": float(w[0])}


def ou_loglik(stats: dict, kappa, s, mu) -> np.ndarray:
    """Exact conditional log-likelihood of an OU with centre `mu` (proposal eq. 2), vectorised over parameter arrays:

        S_{u+D} | S_u ~ N( mu + e^{-kappa D} (S_u - mu),  s^2 (1 - e^{-2 kappa D}) )
    """
    kappa, s, m = np.asarray(kappa, float), np.asarray(s, float), np.asarray(mu, float) - stats["shift"]
    ll = 0.0
    for d, (n, Sa, Sb, Saa, Sbb, Sab) in stats["by_gap"].items():
        f = np.exp(-kappa * d); v = s * s * (1.0 - f * f); w = m * (1.0 - f)          # residual r = b - f a - w
        rr = Sbb - 2 * f * Sab + f * f * Saa - 2 * w * (Sb - f * Sa) + n * w * w
        ll = ll - 0.5 * (n * np.log(2.0 * np.pi * v) + rr / v)
    return ll


def decay_weights(n: int, halflife: float) -> np.ndarray:
    """Exponential observation weights, newest = 1.

    Used for the decayed / quasi-posterior (generalised Bayes) likelihood: it
    down-weights old transitions so the posterior tracks slow parameter drift.
    Note this makes the result a quasi-posterior, not a Bayes posterior -- its
    credible intervals are not automatically calibrated.
    """
    return 0.5 ** ((n - 1 - np.arange(n)) / halflife)
