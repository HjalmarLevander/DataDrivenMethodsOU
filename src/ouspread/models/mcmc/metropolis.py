"""Metropolis-Hastings sampler for p(kappa, s | D)  --  OWNER: <unassigned>

STATUS: stub. Implement `MetropolisHastings.fit`.

This is the proposal's headline estimator. The task is not just "get it to run"
-- grid.py already gives the right answer for this model. The task is to
characterise it: where does MH agree with the exact posterior, and where does it
break down when the model is misspecified (observation noise, regime breaks,
heavy tails)?

Suggested design
----------------
Sample in log space, theta = (log kappa, log s), so the positivity constraint is
automatic and the geometry is closer to Gaussian. Random-walk proposal with a
2x2 covariance adapted during burn-in (Haario-style), targeting ~0.234
acceptance. Reuse `core.ou.ar1_sufficient_stats` so each likelihood evaluation
is O(1) in the window length rather than O(n) -- that is what makes refitting on
every rolling window affordable.

Acceptance checklist (tests/test_mcmc.py)
-----------------------------------------
1. On synthetic OU data, posterior mean of (kappa, s) within MC error of
   `grid.GridPosterior` on the same window. This is the correctness test.
2. Quantiles of p(m* | D) match the grid to within sampling error -- agreeing on
   the means but not the tails would defeat the purpose, since the trading rule
   reads a lower quantile.
3. Rank-normalised R-hat < 1.01 across >= 4 chains; report effective sample size.
4. Prior sensitivity: rerun under at least two priors on log half-life and
   report how far p(m*) moves. The prior is doing real work on short windows.
5. Timing: report ms per fit. If MH is 100x slower than the grid for the same
   answer, that is a finding worth writing down, not something to hide.

Report all of it through `diagnostics()`.
"""
from __future__ import annotations

import numpy as np

from ..base import Estimator, Posterior
from ..registry import register


class MetropolisHastings(Estimator):
    """Random-walk Metropolis-Hastings on (log kappa, log s). NOT IMPLEMENTED."""

    name = "mcmc"

    def __init__(self, n_draws: int = 1000, seed: int | None = None,
                 n_chains: int = 4, burn_in: int = 2000, thin: int = 1) -> None:
        super().__init__(n_draws=n_draws, seed=seed)
        self.n_chains = n_chains
        self.burn_in = burn_in
        self.thin = thin
        self._diag: dict = {}

    def fit(self, y: np.ndarray, rng: np.random.Generator) -> Posterior:
        raise NotImplementedError(
            "MetropolisHastings.fit is not implemented. See the module docstring "
            "for the design and the acceptance checklist, and validate against "
            "models.mcmc.grid.GridPosterior."
        )

    def diagnostics(self) -> dict:
        return dict(self._diag)


register("mcmc", MetropolisHastings)
