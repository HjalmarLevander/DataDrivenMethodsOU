"""Walk-forward backtest engine -- the project's no-look-ahead guarantee.

Every result should come through `run_backtest`: these rules are easy to get wrong and impossible to
audit if reimplemented in five notebooks.

1. The estimator on day t sees only y[t-window:t], never y[t]; the centre is that window's trailing mean.
2. A decision made on day t's close fills at day t+lag's close (lag >= 1; lag 0 would be look-ahead).
3. The rule is told the position it will hold once pending orders fill. A stale position makes rules
   flicker and churn (the first version of this engine did, ~5x too many trades).
4. Costs are charged on the size of every position change: entry or exit c/2, a reversal c.
5. The posterior is refit every `refit_every` days and carried forward in between.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..models.base import Estimator
from ..rules.base import Rule

__all__ = ["BacktestConfig", "BacktestResult", "run_backtest"]


@dataclass(frozen=True)
class BacktestConfig:
    window: int = 252           # estimation window, trading days
    refit_every: int = 5        # days between refits
    lag: int = 1                # execution delay in days; 0 is look-ahead
    cost: float = 0.003         # round-trip cost in spread units
    warmup: int = 0             # extra days to skip after the first fit
    n_draws: int = 1000

    def __post_init__(self) -> None:
        if self.lag < 1:
            raise ValueError("lag must be >= 1: a decision on the close can only fill at a later close; lag=0 is look-ahead")
        if self.window < 30:
            raise ValueError("window < 30 days: AR(1) estimates are not usable")


@dataclass
class BacktestResult:
    pnl: np.ndarray          # per-day net PnL in spread units
    position: np.ndarray     # position held at each close
    threshold: np.ndarray    # entry band in force each day
    reason: list[str]        # what the rule did and why ("switch", "hold", "<gate>_gate", ...)
    costs: np.ndarray
    dates: np.ndarray        # indices into the input series
    meta: dict = field(default_factory=dict)

    @property
    def equity(self) -> np.ndarray:
        return np.cumsum(self.pnl)

    @property
    def n_trades(self) -> int:
        return int(np.sum(np.diff(self.position, prepend=0) != 0))


def run_backtest(y: np.ndarray, estimator: Estimator, rule: Rule,
                 config: BacktestConfig, rng: np.random.Generator) -> BacktestResult:
    """Walk forward through the raw spread level `y`, refitting and trading."""
    y = np.asarray(y, float)
    n, start = y.size, config.window + config.warmup
    if start + config.lag >= n:
        raise ValueError(f"series of length {n} too short for window {config.window}")

    pos, costs, thr = np.zeros(n, int), np.zeros(n), np.full(n, np.nan)
    reason, queue, current, post = [""] * n, {}, 0, None       # queue: fill day -> target position
    for t in range(start, n):
        target = queue.pop(t, current)                          # orders from `lag` days ago fill at today's close
        if target != current:
            costs[t] = config.cost * abs(target - current) / 2
            current = target
        pos[t] = current

        window = y[t - config.window:t]                         # strictly before t
        centre = window.mean()
        if post is None or (t - start) % config.refit_every == 0:
            post = estimator.fit(window - centre, rng)
        pending = queue[max(queue)] if queue else current       # position once every pending order fills
        d = rule.decide(y[t] - centre, post, config.cost, pending)
        queue[t + config.lag] = d.target
        thr[t], reason[t] = d.entry_threshold, d.reason

    pnl = np.zeros(n)
    pnl[1:] = pos[:-1] * np.diff(y) - costs[1:]                 # a position fills at close t, earns from t+1
    s = slice(start, n)
    return BacktestResult(pnl[s], pos[s], thr[s], reason[start:], costs[s], np.arange(start, n),
                          {"estimator": estimator.name, "rule": rule.name,
                           "config": config.__dict__, "diagnostics": estimator.diagnostics()})
