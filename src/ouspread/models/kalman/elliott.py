"""Elliott-van der Hoek-Malcolm state-space spread  --  OWNER: <unassigned>

STATUS: stub. Implement `ElliottKalman.fit`.

Why this exists
---------------
Everything else in this repo assumes the spread is observed exactly. It is not:
bid-ask bounce, stale legs and non-synchronous closes all inject observation
noise. That noise is not harmless -- it biases AR(1) estimates of kappa upward
(the series looks more mean-reverting than it is), which inflates the apparent
edge. This is the single most likely way for the whole study to fool itself.

Model (Elliott et al. 2005, the project's base paper):

    hidden:    x_{k+1} = A + B x_k + C eps_{k+1}
    observed:  y_k     = x_k + D omega_k

Estimate (A, B, C, D) by EM with a Kalman filter/smoother in the E-step; trade
deviations of the *filtered* state, not of the raw observation. Optionally add a
monthly seasonal term to the mean for commodity spreads.

The thing to prove
------------------
Identifiability. C and D trade off against each other and are only weakly
separated on short windows, so run a simulation study first: generate data with
a known D, fit, and report how the estimate of D behaves as the window shortens.
If D is not identified at realistic window lengths, say so -- that is a result.

Acceptance checklist (tests/test_kalman.py)
--------------------------------------------
1. On noise-free synthetic data it recovers the same (kappa, s) as the plug-in
   MLE, and the estimated D collapses toward zero.
2. On synthetic data WITH observation noise it recovers the true kappa where
   the plug-in is biased. Quantify both biases against window length.
3. EM monotonicity: the log-likelihood never decreases across iterations.
4. Report the identifiability study above.
"""
from __future__ import annotations

import numpy as np

from ..base import Estimator, Posterior
from ..registry import register


class ElliottKalman(Estimator):
    """EM-fitted linear Gaussian state space for a noisily observed OU spread.

    NOT IMPLEMENTED. Returns a Posterior over (kappa, s) of the hidden state;
    the observation-noise sd D is exposed through `diagnostics()`.
    """

    name = "kalman"

    def __init__(self, n_draws: int = 1000, seed: int | None = None,
                 max_em_iter: int = 200, tol: float = 1e-6,
                 seasonal: bool = False) -> None:
        super().__init__(n_draws=n_draws, seed=seed)
        self.max_em_iter = max_em_iter
        self.tol = tol
        self.seasonal = seasonal
        self._diag: dict = {}

    def fit(self, y: np.ndarray, rng: np.random.Generator) -> Posterior:
        raise NotImplementedError("ElliottKalman.fit: see module docstring")

    def diagnostics(self) -> dict:
        return dict(self._diag)


register("kalman", ElliottKalman)
