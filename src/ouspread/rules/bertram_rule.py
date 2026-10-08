"""Bertram band switching: long at -m, reverse to short at +m (and back), hold in between.

`quantile` picks m as that quantile of p(m* | D) instead of m*(posterior-mean s). `gate` may veto OPENING
a leg -- it never traps a position that is already on, and a vetoed reversal just closes the old leg.
A gate is the only thing separating an uncertainty filter, a volatility filter and a random skip, so any
difference between them in a backtest is the gate's.

Trades both directions, so it earns twice core.bertram.rate (Bertram's long-only cycle); m* is the same.
"""
from __future__ import annotations

import numpy as np

from ..core.bertram import m_star
from .base import Decision, Rule


class BertramRule(Rule):
    def __init__(self, quantile: float | None = None, gate=None, name: str = "bertram") -> None:
        self.quantile, self.gate, self.name = quantile, gate, name

    def decide(self, x, post, c, position):
        m = float(m_star(post.s.mean(), c)) if self.quantile is None else float(np.quantile(post.m_star_draws(c), self.quantile))
        want = 1 if x <= -m else -1 if x >= m else position
        if want not in (position, 0) and self.gate and not self.gate(post, c):
            return Decision(0, m, f"{self.name}_gate")
        return Decision(want, m, "switch" if want != position else "hold")
