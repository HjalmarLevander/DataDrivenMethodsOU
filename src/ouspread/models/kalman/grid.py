"""Bayesian posterior over (kappa, s, D) for an OU spread seen through observation noise.

The Kalman filter gives the exact likelihood, run on every grid cell at once, so there is no sampler to
validate. noise=False pins D=0: same grid, same prior, no noise term, so "with vs without" is one flag.
Axes: log kappa (half-lives 1.5d-2000d, wide enough to say "random walk"), log of the TOTAL sd
sqrt(s^2+D^2) (well pinned by the data), and the noise share rho = D^2/total variance. Prior: flat on
all three, or log half-life ~ N(log 14d, prior_sd^2) if prior_sd is given. Returns the LATENT s.
"""
from __future__ import annotations

import numpy as np

from ..base import Estimator, Posterior
from ..registry import register

LK = np.linspace(np.log(np.log(2) / 2000), np.log(np.log(2) / 1.5), 48)
LS = np.linspace(-1.2, 1.6, 32)
RHO = np.linspace(0, 0.9, 16)


class KalmanGrid(Estimator):
    def __init__(self, n_draws=1000, seed=None, noise=True, prior_sd=None):
        super().__init__(n_draws, seed)
        self.noise, self.prior_sd, self.name, self._diag = noise, prior_sd, "kgrid" if noise else "kgrid0", {}

    def fit(self, y, rng):
        y = np.asarray(y, float)
        s0, n = max(y.std(), 1e-8), self.n_draws
        K, S, R = np.meshgrid(LK, LS, RHO if self.noise else RHO[:1], indexing="ij")
        phi, st = np.exp(-np.exp(K)), s0 * np.exp(S)
        s2, D2 = st**2 * (1 - R), st**2 * R
        C2 = s2 * (1 - phi**2)
        xp, Pp, ll = 0 * K, s2.copy(), 0 * K
        for v in y:                                           # scalar Kalman filter, vectorised over the grid
            F, e = Pp + D2, v - xp
            G = Pp / F
            ll -= 0.5 * (np.log(F) + e * e / F)
            xp, Pp = phi * (xp + G * e), phi**2 * (1 - G) * Pp + C2
        if self.prior_sd:
            ll -= 0.5 * ((np.log(np.log(2) / np.exp(K)) - np.log(14)) / self.prior_sd) ** 2
        p = np.exp(ll - ll.max()).ravel()
        i = rng.choice(p.size, n, p=p / p.sum())
        jit = lambda ax: (ax[1] - ax[0]) * (rng.random(n) - 0.5)         # spread draws inside their cell
        k = np.exp(K.ravel()[i] + jit(LK))
        st = s0 * np.exp(S.ravel()[i] + jit(LS))
        rho = np.clip(R.ravel()[i] + jit(RHO), 0, 0.9) * self.noise
        self._diag = {"noise_ratio": float(np.mean(np.sqrt(rho / (1 - rho))))}      # D / s
        return Posterior(kappa=k, s=st * np.sqrt(1 - rho))

    def diagnostics(self):
        return self._diag


register("kgrid", KalmanGrid)
register("kgrid0", lambda **kw: KalmanGrid(noise=False, **kw))
