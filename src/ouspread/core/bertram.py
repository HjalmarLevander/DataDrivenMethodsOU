"""Bertram (2010) optimal trading thresholds for an OU spread.

THERE IS ONE IMPLEMENTATION OF THESE FORMULAS AND IT LIVES IN `project.models`.
This module re-exports it under the names the rest of `ouspread` already uses. Do not
add a local copy of a formula here: `scripts/03_replicate.py` is graded against
`project.models`, so a second copy means the test suite checks one implementation while
the replication runs the other, and nothing catches the drift. `tests/test_core.py`
asserts these names are the same objects.

Band-switching rule: go long at -m, reverse to short at +m (and vice versa), so one
"round trip" is two legs and covers a spread distance of 2m. With a round-trip cost c
the per-cycle profit is R = 2m - c and the expected cycle length is

    E[T] = (2 pi / kappa) * erfi( m / (sqrt(2) s) )

giving an expected return per unit time

    rate(m) = R / E[T] = kappa (2m - c) / (2 pi erfi( m / (sqrt(2) s) )).

KEY STRUCTURAL FACT (used everywhere downstream): maximising rate(m) over m gives an m*
that depends on (kappa, sigma) only through s = sigma/sqrt(2 kappa), and on the cost c.
kappa only rescales time -- it changes how fast you earn the rate, not where you enter.
So uncertainty in kappa does NOT move the threshold; it moves the expected trade
duration and the achieved rate.

The first-order condition can be written with Dawson's function F:

    m* = c/2 + sqrt(2) s F( m* / (sqrt(2) s) )

which is a fixed point, not a closed form. See report/research_log/derivation_m_star.md.
It is solved two ways and the test suite checks they agree: a fast interpolation table
(`m_star`) for backtests, and a Brent root-find (`m_star_exact`) as the reference.

`bertram_signal` is the one entry point that applies the rule to an observation and says
long, short or nothing.
"""
from __future__ import annotations

import numpy as np
from scipy.special import erfi

from project.models import bertram_signal, expected_cycle_time as mean_round_trip_time
from project.models import m_star, m_star_foc, rate

__all__ = ["log_erfi", "m_star", "m_star_exact", "rate", "mean_round_trip_time",
           "sharpe_rate", "bertram_signal"]

# ---------------------------------------------------------------- erfi helper
# erfi overflows around u ~ 27; we only ever need its log, and the band search never goes
# past a few stationary sds, so interpolate log(erfi) on a grid.
_UG = np.linspace(1e-6, 12.0, 24_001)
_LOG_ERFI = np.log(erfi(_UG))


def log_erfi(u):
    """log(erfi(u)), clipped to the tabulated range. Array-safe."""
    return np.interp(np.clip(u, 1e-6, 12.0), _UG, _LOG_ERFI)


def m_star_exact(s: float, c: float) -> float:
    """Reference solver: Brent root of the Dawson fixed point. Scalar only.

    Slower than `m_star` but makes no interpolation error, so the tests use it to bound
    the table's error.
    """
    if s <= 0:
        raise ValueError("s must be positive")
    return float(m_star_foc(s, c))


def sharpe_rate(m, kappa, s, c: float, var_T):
    """Bertram's variance-of-rate expression, R^2 Var(T) / E[T]^3.

    `var_T` has to be supplied by the caller. `project.models.trade_length_var` is
    Bertram's closed form for it (eq. 10) if you want to pass that in.
    """
    return (2.0 * m - c) ** 2 * var_T / mean_round_trip_time(m, kappa, s) ** 3
