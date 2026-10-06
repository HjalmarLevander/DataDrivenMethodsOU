"""Walk-forward backtest engine.

This module is the project's no-look-ahead guarantee. Every result in the paper
should come through here rather than through a bespoke loop in someone's
notebook, because the rules below are easy to get wrong individually and
impossible to audit if they are reimplemented five times.

What it enforces
----------------
1. The estimator at date t sees ONLY y[t-window : t]. Never y[t] itself.
2. The spread is centred with a trailing mean from the same window. In-sample
   demeaning is the single most common source of fake mean reversion -- it makes
   a pure random walk show a half-life of a few tens of days.
3. Decisions made at t execute at t+1 (`lag`), at the next close.
4. Costs are charged on every change of position, proportional to the size of
   the change, so a reversal costs twice an entry.
5. Refits happen every `refit_every` days, not every day, and the posterior is
   carried forward in between -- matching what is computationally realistic and
   avoiding a silent advantage for cheap estimators.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..models.base import Estimator, Posterior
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
            raise ValueError(
                "lag must be >= 1: decisions are made on the close and can only "
                "be executed at the next close. lag=0 is look-ahead."
            )
        if self.window < 30:
            raise ValueError("window < 30 days: AR(1) estimates are not usable")


@dataclass
class BacktestResult:
    """Per-day record of everything needed for diagnostics, not just a PnL curve."""

    pnl: np.ndarray                  # per-day net PnL in spread units
    position: np.ndarray             # position held each day
    threshold: np.ndarray            # entry band in force each day
    nsr: np.ndarray                  # NSR each day (nan where undefined)
    reason: list[str]                # why the rule did what it did
    costs: np.ndarray                # cost charged each day
    dates: np.ndarray                # integer indices into the input series
    meta: dict = field(default_factory=dict)

    @property
    def equity(self) -> np.ndarray:
        return np.cumsum(self.pnl)

    @property
    def n_trades(self) -> int:
        return int(np.sum(np.diff(self.position, prepend=0) != 0))


def run_backtest(y: np.ndarray, estimator: Estimator, rule: Rule,
                 config: BacktestConfig, rng: np.random.Generator) -> BacktestResult:
    """Walk forward through `y`, refitting and trading. Returns a BacktestResult.

    `y` is the raw (uncentred) spread level. Centring happens inside, from the
    trailing window only.
    """
    y = np.asarray(y, float)
    n = y.size
    start = config.window + config.warmup
    if start + config.lag >= n:
        raise ValueError(f"series of length {n} too short for window {config.window}")

    pnl = np.zeros(n)
    costs = np.zeros(n)
    pos = np.zeros(n, dtype=int)
    thr = np.full(n, np.nan)
    nsr = np.full(n, np.nan)
    reasons: list[str] = [""] * n

    post: Posterior | None = None
    current = 0
    pending: int | None = None   # decision waiting to be executed
    exec_queue: list[tuple[int, int]] = []

    for t in range(start, n):
        window = y[t - config.window:t]        # strictly before t
        centre = float(window.mean())          # trailing mean, no look-ahead

        if post is None or (t - start) % config.refit_every == 0:
            post = estimator.fit(window - centre, rng)

        x = y[t] - centre                      # today's centred spread
        decision = rule.decide(x, post, config.cost, current)
        thr[t] = decision.entry_threshold
        reasons[t] = decision.reason
        if decision.extras and "nsr" in decision.extras:
            nsr[t] = decision.extras["nsr"]

        # Queue the decision for execution `lag` days from now.
        exec_queue.append((t + config.lag, decision.target))

        # Execute anything due today.
        due = [tgt for (when, tgt) in exec_queue if when == t]
        if due:
            target = due[-1]
            exec_queue = [(w, g) for (w, g) in exec_queue if w > t]
            if target != current:
                # Cost is proportional to the size of the position change: a
                # reversal (-1 -> +1) moves 2 units and costs twice an entry.
                turn = abs(target - current) / 2.0
                costs[t] = turn * config.cost
                current = target

        pos[t] = current
        # PnL accrues to the position held coming into today's move.
        if t > start:
            pnl[t] = pos[t - 1] * (y[t] - y[t - 1]) - costs[t]
        else:
            pnl[t] = -costs[t]

    return BacktestResult(
        pnl=pnl[start:], position=pos[start:], threshold=thr[start:],
        nsr=nsr[start:], reason=reasons[start:], costs=costs[start:],
        dates=np.arange(start, n),
        meta={
            "estimator": estimator.name, "rule": rule.name,
            "config": config.__dict__, "diagnostics": estimator.diagnostics(),
        },
    )
