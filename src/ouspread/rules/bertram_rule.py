"""Bertram band switching: long at -m, reverse to short at +m (and back), hold in between.

`quantile` picks m as that quantile of p(m* | D) instead of m*(posterior-mean s). `gate` may veto OPENING a leg; with
`close=True` a failed gate also closes the open leg. `stop` closes a leg at |x| = stop * s and refuses entries beyond it
(stateless, so it can re-enter if the spread comes back inside the stop). A gate and a stop are the only things separating
an uncertainty filter, a volatility filter and a plain stop, so any difference between them is theirs.

Trades both directions, so it earns twice core.bertram.rate (Bertram's long-only cycle); m* is the same.
"""
from __future__ import annotations

import numpy as np

from ..core.bertram import m_star
from .base import Decision, Rule


class BertramRule(Rule):
    def __init__(self, quantile: float | None = None, gate=None, name: str = "bertram", close: bool = False, stop: float | None = None) -> None:
        self.quantile, self.gate, self.name, self.close, self.stop = quantile, gate, name, close, stop

    def decide(self, x, post, c, position):
        m = float(m_star(post.s.mean(), c)) if self.quantile is None else float(np.quantile(post.m_star_draws(c), self.quantile))
        if self.stop and abs(x) >= self.stop * post.s.mean():
            return Decision(0, m, "stop" if position else "flat")
        want = 1 if x <= -m else -1 if x >= m else position
        if self.gate and not self.gate(post, c) and (want not in (position, 0) or (self.close and position)):
            return Decision(0, m, f"{self.name}_{'exit' if position and want == position else 'gate'}")   # exit: closed mid-leg
        return Decision(want, m, "switch" if want != position else "hold")
