"""ouspread -- optimal entry for mean-reverting spreads under parameter uncertainty.

Layout
------
    core/       OU dynamics and Bertram thresholds. Pure maths, no data.
    simulate/   Synthetic worlds with known truth, and the study runner.
    models/     Estimators of p(kappa, s | data): mle, mcmc, particle_filter, kalman.
    rules/      Trading rules that turn a posterior into a position.
    backtest/   Walk-forward engine, metrics, significance tests.
    data/       Pulling and building real spreads (contract-level futures only).
    validate/   Checks a series must pass before it is trusted.

Dependency direction is strictly downward: core depends on nothing, models
depend on core, rules depend on models, backtest depends on rules. Nothing
depends on simulate or data except the study runner and your own scripts.
"""
__version__ = "0.1.0"

from . import backtest, core, models, rules, simulate, validate

__all__ = ["core", "simulate", "models", "rules", "backtest", "validate", "__version__"]
