"""Models: estimators of p(kappa, s | data).

Add a new one by subclassing `base.Estimator`, putting it in its own
sub-package, and calling `registry.register` at module level. Nothing outside
this package should need to change.
"""
from .base import Estimator, Posterior, SequentialEstimator, point_posterior
from .registry import available, create, register

__all__ = [
    "Estimator", "SequentialEstimator", "Posterior", "point_posterior",
    "create", "register", "available",
]
