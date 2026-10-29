"""Validated numerics: OU dynamics and Bertram thresholds.

Nothing in here estimates anything from data. Keep it that way -- this is the
layer every estimator and rule is allowed to depend on, so it must stay small,
pure and tested.
"""
from .bertram import m_star, m_star_exact, mean_round_trip_time, rate
from .ou import (
    ar1_sufficient_stats, decay_weights, half_life, kappa_from_half_life,
    phi_from_kappa, sigma_from_s, simulate_ou, simulate_ou_tv, gap_stats, ou_loglik,
)

__all__ = [
    "m_star", "m_star_exact", "rate", "mean_round_trip_time",
    "simulate_ou", "simulate_ou_tv", "half_life", "kappa_from_half_life",
    "phi_from_kappa", "sigma_from_s", "ar1_sufficient_stats", "decay_weights",
    "gap_stats", "ou_loglik",
]
