"""Trading rules: posterior in, target position out.

A Rule maps (current spread, Posterior, cost) to a desired position in
{-1, 0, +1}. Separating this from the estimator is what makes the central
comparison fair: hold the rule fixed and swap the estimator, or hold the
estimator fixed and swap the rule, and you know which one caused the change.

Every rule must be causal -- it sees the spread at time t and a posterior fitted
on data up to t, and the engine executes at t+1.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from ..models.base import Posterior

__all__ = ["Decision", "Rule"]


@dataclass(frozen=True)
class Decision:
    """What the rule wants, plus why -- the `why` is what gets diagnosed later."""

    target: int               # -1 short spread, 0 flat, +1 long spread
    entry_threshold: float    # the band actually used, in spread units
    reason: str = ""          # e.g. "nsr_gate", "inside_band", "entry"
    extras: dict | None = None


class Rule(ABC):
    """Base class for trading rules."""

    name: str = "unnamed"

    @abstractmethod
    def decide(self, x: float, post: Posterior, c: float,
               position: int) -> Decision:
        """Target position given spread `x`, posterior `post`, round-trip cost `c`.

        `position` is the position currently held, because these are band-
        switching rules with hysteresis: the exit band is not the entry band,
        so the decision depends on whether you are already in a trade.
        """

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r})"
