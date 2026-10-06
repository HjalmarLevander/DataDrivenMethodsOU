"""Sequential Monte Carlo for time-varying OU parameters  --  OWNER: <unassigned>

STATUS: stub. Implement `BootstrapParticleFilter.reset` and `.step`.

Why this exists
---------------
Every window-based estimator in this repo assumes kappa and s are constant over
the window. A rolling window is a crude fix: short windows are noisy, long
windows are stale, and there is no setting that is right when the parameters
break. A particle filter instead puts a random walk on the parameters

    log kappa_t = log kappa_{t-1} + eta_t,   eta_t ~ N(0, sig_a^2)
    log s_t     = log s_{t-1}     + nu_t,    nu_t  ~ N(0, sig_b^2)

and filters them, so it can in principle adapt faster than any fixed window.

The honest question this sub-project answers: does it actually beat a rolling
window, and on which scenarios? A filter that only wins on the regime-break
scenario it was tuned for has not earned its place.

Suggested design
----------------
Bootstrap filter over particles (log kappa, log s). Propagate by the random
walk, weight by the exact AR(1) transition density of the new observation,
resample systematically when ESS < N/2 (systematic beats multinomial here --
lower variance for the same cost). Start with N = 2000.

Note `sig_a` and `sig_b` are tuning parameters that set how fast the filter
forgets. They must be chosen on the validation period, never on the holdout,
and the sensitivity to them must be reported -- they are the filter's equivalent
of a window length and deserve the same scrutiny.

Acceptance checklist (tests/test_particle_filter.py)
-----------------------------------------------------
1. Constant-parameter scenario: no worse than a 252-day rolling window. If the
   filter loses where the window is correctly specified, the forgetting rate is
   too fast.
2. Regime-break and drift scenarios: strictly better, and report how many days
   it takes to re-converge after a break.
3. Degeneracy: log ESS over time; a filter that collapses to a handful of
   particles is not giving a posterior whatever it prints.
4. Metric to report, per scenario: mean |log s_hat - log s_true|,
   mean |log kappa_hat - log kappa_true|, and mean % error in m*(s_hat) -- the
   last one is what actually hits the trading rule.
5. Seed stability: rerun with >= 20 seeds and report MC standard errors.

A compare-against-rolling-windows harness lives in experiments/; see
experiments/README.md.
"""
from __future__ import annotations

import numpy as np

from ..base import Posterior, SequentialEstimator
from ..registry import register


class BootstrapParticleFilter(SequentialEstimator):
    """Bootstrap SMC over (log kappa, log s) random walks. NOT IMPLEMENTED."""

    name = "pf"

    def __init__(self, n_draws: int = 1000, seed: int | None = None,
                 n_particles: int = 2000, sig_a: float = 0.02,
                 sig_b: float = 0.015, ess_frac: float = 0.5) -> None:
        super().__init__(n_draws=n_draws, seed=seed)
        self.n_particles = n_particles
        self.sig_a = sig_a      # innovation sd of log kappa
        self.sig_b = sig_b      # innovation sd of log s
        self.ess_frac = ess_frac
        self._diag: dict = {}

    def reset(self, rng: np.random.Generator) -> None:
        raise NotImplementedError("BootstrapParticleFilter.reset: see module docstring")

    def step(self, y_t: float, y_prev: float) -> Posterior:
        raise NotImplementedError("BootstrapParticleFilter.step: see module docstring")

    def diagnostics(self) -> dict:
        return dict(self._diag)


register("pf", BootstrapParticleFilter)
