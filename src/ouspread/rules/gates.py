"""Gate statistics, oriented so that higher = better, and the threshold wrapper that turns one into a gate."""
from __future__ import annotations

import numpy as np

from ..core.bertram import m_star


def _rate(p, c):
    """p(rate | D) at the band we would actually trade."""
    return p.rate_draws(float(m_star(p.s.mean(), c)), c)


STATS = {
    "rate_q20": lambda p, c: np.quantile(_rate(p, c), 0.2),   # lower credible bound on the net rate
    "rate_mean": lambda p, c: _rate(p, c).mean(),             # the same, ignoring the uncertainty
    "kappa_q20": lambda p, c: np.quantile(p.kappa, 0.2),      # scale-free: how fast the spread reverts, lower credible bound
    "nsr": lambda p, c: -p.nsr(c),                            # the proposal's gate: Std(m*)/Mean(m*)
    "vol": lambda p, c: -p.s.mean(),                          # control: just trade less when volatile
}


def gate(stat: str, thr: float):
    return lambda p, c: STATS[stat](p, c) >= thr
