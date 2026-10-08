"""Performance and decision-quality metrics.

False-entry rate (the proposal's stop-out metric) is not implemented yet: it needs the centred spread per
day and a stop rule applied identically to every method. The old stub was wrong, so it was removed.
"""
from __future__ import annotations

import numpy as np

from .engine import BacktestResult

__all__ = ["sharpe", "max_drawdown", "trade_durations", "summarize"]


def sharpe(pnl: np.ndarray, annualise: bool = True) -> float:
    sd = float(np.std(pnl, ddof=1)) if len(pnl) > 1 else 0.0
    return float("nan") if sd == 0 else float(np.mean(pnl) / sd * (np.sqrt(252) if annualise else 1))


def max_drawdown(pnl: np.ndarray) -> float:
    eq = np.cumsum(pnl)
    return float(np.max(np.maximum.accumulate(eq) - eq))


def trade_durations(position: np.ndarray) -> np.ndarray:
    """Days each completed position was held (a reversal ends one and starts the next)."""
    ch = np.flatnonzero(np.diff(np.asarray(position, int), prepend=0) != 0)
    held = np.asarray(position)[ch][:-1] != 0
    return np.diff(ch)[held].astype(float)


def summarize(r: BacktestResult) -> dict:
    dur = trade_durations(r.position)
    return {"estimator": r.meta.get("estimator"), "rule": r.meta.get("rule"),
            "sharpe": sharpe(r.pnl), "total_pnl": float(r.pnl.sum()), "max_drawdown": max_drawdown(r.pnl),
            "n_trades": r.n_trades, "median_duration": float(np.median(dur)) if dur.size else float("nan"),
            "total_cost": float(r.costs.sum()), "time_in_market": float(np.mean(r.position != 0)),
            "gate_rate": float(np.mean([x.endswith("_gate") for x in r.reason]))}
