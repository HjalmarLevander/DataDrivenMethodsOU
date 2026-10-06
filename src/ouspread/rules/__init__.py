"""Trading rules. Swap these independently of the estimator."""
from .base import Decision, Rule
from .bertram_rule import BertramPointRule, BertramPosteriorRule, VolatilityFilterRule
from .zscore import ZScoreRule

__all__ = [
    "Rule", "Decision", "ZScoreRule",
    "BertramPointRule", "BertramPosteriorRule", "VolatilityFilterRule",
]
