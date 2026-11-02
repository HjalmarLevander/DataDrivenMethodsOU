"""Compatibility estimator contract shared with the delivered project package."""

from abc import abstractmethod
import numpy as np
from project.models import Estimator, Posterior, point_posterior


class SequentialEstimator(Estimator):
    """For estimators that process one observation at a time (particle filter).

    These are not naturally window-based: refitting from scratch on every
    rolling window throws away the whole point of a filter. Implement `reset`
    and `step`, and the default `fit` just replays the window, so a sequential
    estimator still drops into the window-based engine unchanged -- while a
    streaming backtest can call `step` directly and pay O(1) per day.
    """

    @abstractmethod
    def reset(self, rng: np.random.Generator) -> None:
        """Re-initialise the filter state from the prior."""

    @abstractmethod
    def step(self, y_t: float, y_prev: float) -> Posterior:
        """Absorb one new observation and return the current posterior."""

    def fit(self, y: np.ndarray, rng: np.random.Generator) -> Posterior:
        self.reset(rng)
        post = None
        for t in range(1, len(y)):
            post = self.step(float(y[t]), float(y[t - 1]))
        if post is None:
            raise ValueError("need at least two observations")
        return post
