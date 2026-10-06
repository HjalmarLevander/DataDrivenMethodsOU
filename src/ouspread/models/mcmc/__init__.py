"""Bayesian posteriors over (kappa, s).

`grid.GridPosterior` is exact and works today; `metropolis.MetropolisHastings`
is the sampler under study. Validate the sampler against the grid -- for a
two-parameter model the grid is ground truth.
"""
from .grid import GridPosterior, draw_from_grid, log_posterior_grid
from .metropolis import MetropolisHastings

__all__ = ["GridPosterior", "MetropolisHastings", "log_posterior_grid", "draw_from_grid"]
