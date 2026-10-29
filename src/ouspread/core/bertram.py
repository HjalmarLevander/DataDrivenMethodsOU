"""Bertram (2010) optimal trading thresholds for an OU spread.

Band-switching rule: go long at -m, reverse to short at +m (and vice versa), so
one "round trip" is two legs and covers a spread distance of 2m. With a
round-trip cost c the per-cycle profit is R = 2m - c and the expected cycle
length is

    E[T] = (2 pi / kappa) * erfi( m / (sqrt(2) s) )

giving an expected return per unit time

    rate(m) = R / E[T] = kappa (2m - c) / (2 pi erfi( m / (sqrt(2) s) )).

KEY STRUCTURAL FACT (used everywhere downstream): maximising rate(m) over m
gives an m* that depends on (kappa, sigma) only through s = sigma/sqrt(2 kappa),
and on the cost c. kappa only rescales time -- it changes how fast you earn the
rate, not where you enter. So uncertainty in kappa does NOT move the threshold;
it moves the expected trade duration and the achieved rate.

The first-order condition can be written with Dawson's function F:

    m* = c/2 + sqrt(2) s F( m* / (sqrt(2) s) )

which is a fixed point, not a closed form. See report/research_log/derivation_m_star.md. This
module solves it two ways and the test suite checks they agree: a fast
interpolation table (`m_star`) for backtests, and a Brent root-find
(`m_star_exact`) as the reference implementation.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.special import dawsn, erfi

__all__ = ["log_erfi", "m_star", "m_star_exact", "rate", "mean_round_trip_time", "sharpe_rate"]

# ---------------------------------------------------------------- erfi helper
# erfi overflows around u ~ 27; we only ever need its log, and the band search
# never goes past a few stationary sds, so interpolate log(erfi) on a grid.
_UG = np.linspace(1e-6, 12.0, 24_001)
_LOG_ERFI = np.log(erfi(_UG))


def log_erfi(u):
    """log(erfi(u)), clipped to the tabulated range. Array-safe."""
    return np.interp(np.clip(u, 1e-6, 12.0), _UG, _LOG_ERFI)


# ------------------------------------------------- optimal threshold: fast path
# In scaled units u = m / (sqrt(2) s) and chat = c / (sqrt(2) s) the objective
# (2u - chat) / erfi(u) depends on chat alone, so u*(chat) is a one-dimensional
# table that can be built once at import and reused for every (s, c).
_UU = np.linspace(1e-4, 6.0, 30_000)
_EU = erfi(_UU)
_CH = np.exp(np.linspace(np.log(1e-3), np.log(10.0), 800))


def _build_ustar() -> np.ndarray:
    out = np.empty_like(_CH)
    for i, ch in enumerate(_CH):
        g = np.where(2 * _UU > ch, (2 * _UU - ch) / _EU, -np.inf)
        out[i] = _UU[int(np.argmax(g))]
    return out


_USTAR = _build_ustar()


def m_star(s, c: float):
    """Optimal entry half-width for stationary sd `s` and round-trip cost `c`.

    Vectorised over `s`, which is what makes a posterior sweep cheap: push a
    whole array of posterior draws of s through in one call to get p(m* | D).
    """
    s = np.asarray(s, float)
    chat = np.clip(c / (np.sqrt(2.0) * s), _CH[0], _CH[-1])
    return np.sqrt(2.0) * s * np.interp(np.log(chat), np.log(_CH), _USTAR)


def m_star_exact(s: float, c: float) -> float:
    """Reference solver: Brent root of the Dawson fixed point. Scalar only.

    Slower than `m_star` but makes no interpolation error, so the tests use it
    to bound the table's error.
    """
    if s <= 0:
        raise ValueError("s must be positive")

    def g(m: float) -> float:
        return m - c / 2.0 - np.sqrt(2.0) * s * dawsn(m / (np.sqrt(2.0) * s))

    lo = c / 2.0 + 1e-12
    hi = c / 2.0 + 20.0 * s
    return float(brentq(g, lo, hi, xtol=1e-14, rtol=1e-14))


# ----------------------------------------------------------------- objectives
def rate(m, kappa, s, c: float):
    """Expected net return per day for band half-width `m`. Broadcasting-safe."""
    return kappa * (2.0 * m - c) / (2.0 * np.pi * np.exp(log_erfi(m / (np.sqrt(2.0) * s))))


def mean_round_trip_time(m, kappa, s):
    """E[T] in days for a full long -> short -> long cycle."""
    return 2.0 * np.pi * np.exp(log_erfi(m / (np.sqrt(2.0) * s))) / kappa


def sharpe_rate(m, kappa, s, c: float, var_T):
    """Bertram's variance-of-rate expression, R^2 Var(T) / E[T]^3.

    `var_T` has to be supplied by the caller -- Bertram's closed form for it is
    not implemented here yet. This is the hook for the Sharpe-objective variant
    of the optimum; the proposal currently optimises the return rate only.
    """
    E_T = mean_round_trip_time(m, kappa, s)
    return (2.0 * m - c) ** 2 * var_T / E_T ** 3
