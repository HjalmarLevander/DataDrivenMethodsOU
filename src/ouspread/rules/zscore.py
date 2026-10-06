"""The Gatev et al. (2006) z-score rule -- the literature benchmark.

Enter when |x| exceeds `entry` stationary sds, exit at `exit_`. The canonical
choice is entry = 2, exit = 0. It uses no cost information and no parameter
uncertainty, which is the point: it is the thing the proposal claims to improve
on, so it must be implemented faithfully rather than handicapped.

Note it still needs an estimate of the stationary sd s, so it is not free of
estimation error -- it just ignores the uncertainty around it. That makes
"z=2 with a posterior mean s" a legitimate and informative middle rung on the
ablation ladder.
"""
from __future__ import annotations

import numpy as np

from ..models.base import Posterior
from .base import Decision, Rule


class ZScoreRule(Rule):
    name = "zscore"

    def __init__(self, entry: float = 2.0, exit_: float = 0.0) -> None:
        if exit_ > entry:
            raise ValueError("exit band must not exceed entry band")
        self.entry = entry
        self.exit_ = exit_

    def decide(self, x: float, post: Posterior, c: float, position: int) -> Decision:
        s = float(np.mean(post.s))
        enter, leave = self.entry * s, self.exit_ * s

        if position != 0:
            # Hysteresis: hold until the spread comes back inside the exit band.
            if (position > 0 and x >= -leave) or (position < 0 and x <= leave):
                return Decision(0, enter, "exit")
            return Decision(position, enter, "hold")

        if x <= -enter:
            return Decision(+1, enter, "entry")
        if x >= enter:
            return Decision(-1, enter, "entry")
        return Decision(0, enter, "inside_band")
