"""Plug-in AR(1) maximum likelihood -- the point-estimate baseline.

This is the thing the proposal argues against: it hands the Bertram formula a
single (kappa, s) as if it were known, which is exactly Bertram's assumption.
Everything else in models/ has to beat this to justify its complexity.

Two variants are provided because the naive one has a known, large, downward
bias in phi on short windows (Marriott & Pope 1954; Kendall 1954). That bias
makes a random walk look mean-reverting, so comparing a fancy posterior against
the *uncorrected* plug-in would be an unfair fight -- the bias-corrected version
is the honest baseline.
"""
from __future__ import annotations

import numpy as np

from ..base import Estimator, Posterior, point_posterior
from ..registry import register

PHI_MIN, PHI_MAX = 1e-3, 0.9995


def _ar1_fit(y: np.ndarray, bias_correct: bool) -> tuple[float, float]:
    a, b = y[:-1], y[1:]
    denom = float((a * a).sum())
    if denom <= 0:
        raise ValueError("degenerate window: zero variance")
    phi = float((a * b).sum() / denom)
    if bias_correct:
        # First-order correction for the downward OLS bias in an AR(1).
        phi = phi + (1.0 + 3.0 * phi) / len(b)
    clipped = min(max(phi, PHI_MIN), PHI_MAX)
    kappa = -np.log(clipped)
    resid = b - clipped * a
    s = float(np.std(resid) / np.sqrt(1.0 - clipped ** 2))
    return kappa, max(s, 1e-12)


class PluginMLE(Estimator):
    """Uncorrected OLS/MLE plug-in.

    WARNING: `phi` is clipped at 0.9995, which silently turns a non-reverting
    fit into a ~1386-day half-life rather than reporting failure. `self._clipped`
    records whether that happened -- check it before trusting a result.
    """

    name = "mle"

    def __init__(self, n_draws: int = 1, seed: int | None = None,
                 bias_correct: bool = False) -> None:
        super().__init__(n_draws=1, seed=seed)
        self.bias_correct = bias_correct
        self._clipped = False

    def fit(self, y: np.ndarray, rng: np.random.Generator) -> Posterior:
        kappa, s = _ar1_fit(np.asarray(y, float), self.bias_correct)
        self._clipped = bool(np.isclose(np.exp(-kappa), PHI_MAX))
        return point_posterior(kappa, s)

    def diagnostics(self) -> dict:
        return {"phi_clipped": self._clipped}


class PluginMLEBiasCorrected(PluginMLE):
    """Plug-in with the Kendall / Marriott-Pope first-order bias correction."""

    name = "mle_bc"

    def __init__(self, n_draws: int = 1, seed: int | None = None) -> None:
        super().__init__(seed=seed, bias_correct=True)


register("mle", PluginMLE)
register("mle_bc", PluginMLEBiasCorrected)
