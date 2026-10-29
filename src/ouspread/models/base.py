"""The estimator contract.

This is the one interface the whole project agrees on. A new estimator (MCMC,
particle filter, Kalman, anything else) is a subclass of `Estimator` and nothing
else in the repo needs to change: the backtest engine, the trading rules and the
diagnostics all speak only to this interface.

The output of every estimator is a `Posterior` -- a bag of draws of (kappa, s).
Point estimators are not a special case: they return a Posterior with a single
repeated draw. That way a rule that reads quantiles of p(m* | D) works
unmodified on an MLE, and the comparison between "point estimate" and
"full posterior" is a genuine apples-to-apples one rather than two code paths.

Why (kappa, s) and not (kappa, sigma): see core/bertram.py. The entry threshold
is a function of s and the cost alone, so this parameterisation makes the
uncertainty that matters for entry (in s) separate from the uncertainty that
matters for timing (in kappa).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from ..core.bertram import m_star, mean_round_trip_time, rate

__all__ = ["Posterior", "Estimator", "point_posterior"]


@dataclass(frozen=True)
class Posterior:
    """Draws from p(kappa, s | data), and of the centre mu when the estimator estimates it.

    kappa, s : (n_draws,) float arrays, paired element-wise -- draw i is the
    joint pair (kappa[i], s[i]). Keeping them paired matters: kappa and s are
    correlated in the posterior and marginal summaries would lose that.
    mu : optional (n_draws,) centre draws, paired the same way. None means the
    estimator was handed a centred window and the centre is not its business.
    """

    kappa: np.ndarray
    s: np.ndarray
    mu: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.kappa.shape != self.s.shape:
            raise ValueError("kappa and s must have matching shapes")
        if self.kappa.ndim != 1:
            raise ValueError("kappa and s must be 1-D")
        if np.any(self.kappa <= 0) or np.any(self.s <= 0):
            raise ValueError("kappa and s must be strictly positive")
        if self.mu is not None and self.mu.shape != self.kappa.shape:
            raise ValueError("mu must match kappa and s")

    @property
    def n_draws(self) -> int:
        return self.kappa.size

    @property
    def is_degenerate(self) -> bool:
        """True for a point estimate dressed up as a posterior."""
        return self.n_draws == 1 or (np.ptp(self.kappa) == 0 and np.ptp(self.s) == 0)

    # -- pushforwards through the Bertram map -------------------------------
    def m_star_draws(self, c: float) -> np.ndarray:
        """p(m* | D): the induced distribution of the optimal entry threshold."""
        return m_star(self.s, c)

    def boundaries(self, c: float) -> tuple[np.ndarray, np.ndarray]:
        """Per-draw entry boundaries (lower, upper) = (mu - m*, mu + m*): buy at or below lower, sell at or above upper.
        These are what the proposal's p_buy and p_sell (eq. 4) count against."""
        if self.mu is None:
            raise ValueError("boundaries need centre draws; this posterior has none")
        m = self.m_star_draws(c)
        return self.mu - m, self.mu + m

    def rate_draws(self, m, c: float) -> np.ndarray:
        """p(rate | D) at a fixed band `m`. Depends on kappa, unlike m*."""
        return rate(m, self.kappa, self.s, c)

    def duration_draws(self, m) -> np.ndarray:
        """p(E[T] | D) at a fixed band `m`."""
        return mean_round_trip_time(m, self.kappa, self.s)

    def nsr(self, c: float) -> float:
        """Noise-to-signal ratio of the threshold, Std(m*) / Mean(m*).

        The proposal's gate. Zero by construction for a point estimator, which
        is exactly why a point estimator cannot implement this signal at all.
        """
        ms = self.m_star_draws(c)
        mu = float(np.mean(ms))
        return float("inf") if mu <= 0 else float(np.std(ms) / mu)

    def summary(self, c: float) -> dict:
        ms = self.m_star_draws(c)
        return {
            "n_draws": self.n_draws,
            "kappa_mean": float(np.mean(self.kappa)),
            "half_life_mean": float(np.mean(np.log(2.0) / self.kappa)),
            "s_mean": float(np.mean(self.s)),
            "m_star_mean": float(np.mean(ms)),
            "m_star_sd": float(np.std(ms)),
            "nsr": self.nsr(c),
        }


def point_posterior(kappa: float, s: float, mu: float | None = None) -> Posterior:
    """Wrap a point estimate so it satisfies the Posterior contract."""
    return Posterior(kappa=np.array([float(kappa)]), s=np.array([float(s)]),
                     mu=None if mu is None else np.array([float(mu)]))


class Estimator(ABC):
    """Base class for everything that turns a spread window into a Posterior.

    Contract
    --------
    `fit(y)` sees ONLY data the trader would have had at the decision date. The
    backtest engine enforces this by slicing, but do not reach outside `y` --
    no global means, no full-sample standardisation, no peeking at a test set.

    `fit` must be callable repeatedly on different windows and must not carry
    state between unrelated windows unless the estimator is explicitly
    sequential (see `SequentialEstimator`).

    Implementations should be deterministic given `rng`, so a run can be
    reproduced from a seed alone.
    """

    #: short identifier used in result tables and CLI flags; override it
    name: str = "unnamed"

    def __init__(self, n_draws: int = 1000, seed: int | None = None) -> None:
        self.n_draws = n_draws
        self.seed = seed

    @abstractmethod
    def fit(self, y: np.ndarray, rng: np.random.Generator) -> Posterior:
        """Return draws of (kappa, s) given the observed spread window `y`.

        `y` is assumed already centred (see rules/ for how the centre is
        estimated out of sample). Return a Posterior, never raw arrays.
        """

    def diagnostics(self) -> dict:
        """Optional: convergence stats, acceptance rates, ESS, timings.

        Reported alongside results. An estimator whose diagnostics say it did
        not converge should say so here rather than silently returning draws.
        """
        return {}

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r}, n_draws={self.n_draws})"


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
