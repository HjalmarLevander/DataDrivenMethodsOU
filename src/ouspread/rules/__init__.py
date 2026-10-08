"""Trading rules. Swap these independently of the estimator."""
from .base import Decision, Rule
from .bertram_rule import BertramRule
from .gates import STATS, gate
from .zscore import ZScoreRule

__all__ = ["Rule", "Decision", "ZScoreRule", "BertramRule", "STATS", "gate"]
