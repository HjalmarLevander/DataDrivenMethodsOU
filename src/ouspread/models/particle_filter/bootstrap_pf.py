"""Bootstrap particle filter over (log kappa, log s) as random walks.

Rolling windows assume the parameters are constant over the window: short ones
are noisy, long ones are stale, and neither is right when the parameters move.
This filter lets them drift instead, so it can adapt without a window at all.

sig_a / sig_b set how fast it forgets -- the filter's version of a window
length, and tuned on validation only.
"""
from __future__ import annotations

import numpy as np

from ..base import Posterior, SequentialEstimator
from ..registry import register


class BootstrapParticleFilter(SequentialEstimator):
    name = "pf"

    def __init__(self, n_draws=1000, seed=None, n_particles=2000,
                 sig_a=0.02, sig_b=0.015, ess_frac=0.5):
        super().__init__(n_draws=n_draws, seed=seed)
        self.n_particles, self.sig_a, self.sig_b = n_particles, sig_a, sig_b
        self.ess_frac, self._s0, self._ess = ess_frac, 0.02, []

    def reset(self, rng):
        n = self.n_particles
        self._rng = rng
        self.a = rng.normal(np.log(0.035), 1.0, n)      # log kappa
        self.b = rng.normal(np.log(self._s0), 0.7, n)   # log s
        self.lw = np.full(n, -np.log(n))   # log weights: underflow-safe
        self._ess = []

    def step(self, y_t, y_prev):
        n = self.n_particles
        self.a += self.sig_a * self._rng.standard_normal(n)
        self.b += self.sig_b * self._rng.standard_normal(n)
        phi = np.exp(-np.exp(self.a))
        sd = np.exp(self.b) * np.sqrt(1 - phi**2)
        self.lw += -0.5 * ((y_t - phi * y_prev) / sd)**2 - np.log(sd)
        self.lw -= self.lw.max()

        ess = 1.0 / np.sum(self.w**2)
        self._ess.append(ess)
        if ess < self.ess_frac * n:
            i = self._rng.choice(n, n, p=self.w)
            self.a, self.b = self.a[i], self.b[i]
            self.lw = np.full(n, -np.log(n))
        return self._posterior()

    @property
    def w(self):
        w = np.exp(self.lw - self.lw.max())
        return w / w.sum()

    def _posterior(self):
        i = self._rng.choice(self.n_particles, self.n_draws, p=self.w)
        return Posterior(kappa=np.exp(self.a[i]), s=np.exp(self.b[i]))

    def fit(self, y, rng):
        self._s0 = max(float(np.std(y)), 1e-6)   # scale the prior to the data
        return super().fit(np.asarray(y, float), rng)

    def diagnostics(self):
        e = np.array(self._ess) if self._ess else np.array([np.nan])
        return {"mean_ess": float(np.nanmean(e)), "min_ess": float(np.nanmin(e))}


register("pf", BootstrapParticleFilter)
