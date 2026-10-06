"""Simulation logic: synthetic worlds with known truth, and the study runner.

Start here. A model that cannot recover parameters when the model is exactly
right has nothing to say about markets.
"""
from .scenarios import SCENARIOS, Path, Scenario, available, get
from .study import StudyConfig, aggregate, recovery_error, run_study

__all__ = [
    "Scenario", "Path", "SCENARIOS", "get", "available",
    "StudyConfig", "run_study", "aggregate", "recovery_error",
]
