"""Elliott et al. (2005): OU state observed with noise, fitted by EM.

    x_t = phi x_{t-1} + C eps      (hidden spread)
    y_t = x_t + D w                (what we see)

Why it matters: white observation noise biases the plain AR(1) estimate of phi
DOWNWARD, so a sluggish spread looks fast-reverting and the edge looks bigger
than it is. This separates the two -- D is the part that is not tradable.

EM gives a point estimate, so the Posterior returned is degenerate. Uncertainty
is the particle filter's job; this is here to measure D.
"""
from __future__ import annotations

import numpy as np

from ..base import Estimator, point_posterior
from ..registry import register


def kalman_em(y, n_iter=30, tol=1e-7):
    """Returns (phi, C, D, loglik). Filter + RTS smoother E-step, closed-form M-step."""
    n = len(y)
    phi, C, D, ll_old = 0.9, np.std(y) * 0.4, np.std(y) * 0.4, -np.inf
    for _ in range(n_iter):
        xp, Pp, xf, Pf = (np.empty(n) for _ in range(4))
        xp[0], Pp[0], ll = 0.0, C**2 / (1 - phi**2), 0.0
        for t in range(n):
            if t:
                xp[t], Pp[t] = phi * xf[t-1], phi**2 * Pf[t-1] + C**2
            S = Pp[t] + D**2
            v = y[t] - xp[t]
            ll -= 0.5 * (np.log(2 * np.pi * S) + v * v / S)
            K = Pp[t] / S
            xf[t], Pf[t] = xp[t] + K * v, (1 - K) * Pp[t]

        xs, Ps, Px = xf.copy(), Pf.copy(), np.zeros(n)
        for t in range(n - 2, -1, -1):
            J = phi * Pf[t] / Pp[t+1]
            xs[t] = xf[t] + J * (xs[t+1] - xp[t+1])
            Ps[t] = Pf[t] + J * J * (Ps[t+1] - Pp[t+1])
            Px[t+1] = J * Ps[t+1]

        S11 = (Ps[:-1] + xs[:-1]**2).sum()
        S10 = (Px[1:] + xs[1:] * xs[:-1]).sum()
        S00 = (Ps[1:] + xs[1:]**2).sum()
        phi = float(np.clip(S10 / S11, 1e-4, 0.9999))
        C = np.sqrt(max((S00 - phi * S10) / (n - 1), 1e-14))
        D = np.sqrt(max(np.mean((y - xs)**2 + Ps), 1e-14))
        if ll - ll_old < tol * abs(ll_old):
            break
        ll_old = ll
    return phi, C, D, ll


class ElliottKalman(Estimator):
    """EM-fitted state space. `diagnostics()['noise_ratio']` = D / stationary sd."""

    name = "kalman"

    def fit(self, y, rng):
        y = np.asarray(y, float)
        phi, C, D, ll = kalman_em(y)
        s = C / np.sqrt(1 - phi**2)
        self._diag = {"phi": phi, "D": D, "loglik": ll, "noise_ratio": D / s}
        return point_posterior(-np.log(phi), s)

    def diagnostics(self):
        return getattr(self, "_diag", {})


register("kalman", ElliottKalman)
