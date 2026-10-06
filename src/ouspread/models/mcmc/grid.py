"""Exact grid posterior over (kappa, s) -- the reference the sampler must match.

For a two-parameter model there is no need to sample at all: evaluate the log
posterior on a grid, normalise, and draw from it directly. That is exact up to
grid resolution, which makes it the ground truth for validating the
Metropolis-Hastings sampler in metropolis.py. If MH and the grid disagree on
this model, MH is wrong -- not the grid.

It is also a perfectly good production estimator here. Treat MH as the thing
being *studied* (how does an approximate sampler behave, where does it fail),
not as the only way to get a posterior.

Likelihood: the exact AR(1) transition density, in terms of the sufficient
statistics from core.ou.ar1_sufficient_stats, so a decayed/quasi-posterior
weighting costs nothing extra.
"""
from __future__ import annotations

import numpy as np

from ...core.ou import ar1_sufficient_stats
from ..base import Estimator, Posterior
from ..registry import register

#: log-kappa grid: half-lives from ~0.6 to ~170 days, which brackets anything
#: a daily spread study plausibly cares about.
LOG_KAPPA_GRID = np.linspace(np.log(0.004), np.log(1.2), 80)

#: Prior on log half-life: N(log 14 days, 1.5^2). Weak, but it does real work --
#: it is what stops the sampler wandering into the non-reverting corner where
#: the likelihood is flat. Prior sensitivity must be reported, not assumed away.
PRIOR_LOG_HALF_LIFE = (np.log(14.0), 1.5)


def log_posterior_grid(y: np.ndarray, w: np.ndarray | None = None,
                       prior_log_kappa: tuple[float, float] | None = None,
                       prior_log_s_sd: float = 1.5):
    """Return (log_kappa_grid, log_s_grid, log_posterior) on a 2-D grid.

    The log-s grid is centred on the sample sd of the window, so it adapts to
    the scale of the spread rather than assuming units.
    """
    y = np.asarray(y, float)
    st = ar1_sufficient_stats(y, w)
    s0 = max(float(np.std(y)), 1e-8)
    log_s_grid = np.log(s0) + np.linspace(-1.2, 1.6, 64)

    if prior_log_kappa is None:
        mu_hl, sd_hl = PRIOR_LOG_HALF_LIFE
        prior_log_kappa = (np.log(np.log(2.0)) - mu_hl, sd_hl)

    K = np.exp(LOG_KAPPA_GRID)[:, None]
    S = np.exp(log_s_grid)[None, :]
    phi = np.exp(-K)
    v = S ** 2 * (1.0 - phi ** 2)

    loglik = -0.5 * (
        st["W"] * np.log(2.0 * np.pi * v)
        + (st["Szz"] - 2.0 * phi * st["Sxz"] + phi ** 2 * st["Sxx"]) / v
    )
    logprior = (
        -0.5 * ((LOG_KAPPA_GRID[:, None] - prior_log_kappa[0]) / prior_log_kappa[1]) ** 2
        - 0.5 * ((log_s_grid[None, :] - np.log(s0)) / prior_log_s_sd) ** 2
    )
    return LOG_KAPPA_GRID, log_s_grid, loglik + logprior


def draw_from_grid(log_s_grid: np.ndarray, logpost: np.ndarray, n: int,
                   rng: np.random.Generator) -> Posterior:
    """Sample cells by weight, then jitter uniformly inside each cell.

    The jitter matters: without it the draws are confined to grid nodes and the
    pushforward p(m* | D) inherits a spurious discreteness.
    """
    p = np.exp(logpost - logpost.max())
    p /= p.sum()
    idx = rng.choice(p.size, size=n, p=p.ravel())
    i, j = np.unravel_index(idx, p.shape)
    dk = LOG_KAPPA_GRID[1] - LOG_KAPPA_GRID[0]
    ds = log_s_grid[1] - log_s_grid[0]
    kappa = np.exp(LOG_KAPPA_GRID[i] + dk * (rng.random(n) - 0.5))
    s = np.exp(log_s_grid[j] + ds * (rng.random(n) - 0.5))
    return Posterior(kappa=kappa, s=s)


class GridPosterior(Estimator):
    """Exact (up to grid resolution) Bayesian posterior for the OU AR(1) model.

    `decay_halflife` switches on exponentially decayed observation weights,
    turning this into a quasi-posterior that tracks drifting parameters. Set it
    to None for the textbook stationary posterior.
    """

    name = "grid"

    def __init__(self, n_draws: int = 1000, seed: int | None = None,
                 decay_halflife: float | None = None) -> None:
        super().__init__(n_draws=n_draws, seed=seed)
        self.decay_halflife = decay_halflife

    def fit(self, y: np.ndarray, rng: np.random.Generator) -> Posterior:
        y = np.asarray(y, float)
        w = None
        if self.decay_halflife is not None:
            from ...core.ou import decay_weights
            w = decay_weights(len(y) - 1, self.decay_halflife)
        _, log_s_grid, lp = log_posterior_grid(y, w)
        return draw_from_grid(log_s_grid, lp, self.n_draws, rng)


register("grid", GridPosterior)
