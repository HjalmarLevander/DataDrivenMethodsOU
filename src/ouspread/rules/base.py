"""Trading rules: posterior in, target position out.

A Rule maps (centred spread, Posterior, cost, position) to a target in {-1, 0, +1}. Keeping this apart
from the estimator is what makes comparisons fair: hold the rule fixed and swap the estimator, or the
reverse, and you know which one moved the result. Rules must be causal; the engine fills at a later close.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from ..models.base import Posterior

__all__ = ["Decision", "Rule"]


@dataclass(frozen=True)
class Decision:
    target: int               # -1 short the spread, 0 flat, +1 long
    entry_threshold: float    # the band in force, in spread units
    reason: str = ""


class Rule(ABC):
    name: str = "unnamed"

    @abstractmethod
    def decide(self, x: float, post: Posterior, c: float, position: int) -> Decision:
        """`position` is what the book will hold once pending orders fill (rules have hysteresis)."""
