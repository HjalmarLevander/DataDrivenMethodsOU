"""Performance and decision-quality metrics.

Sharpe alone is not enough to judge this project. The hypothesis is about entry
timing and drawdowns, so the decision-quality metrics (false-entry rate, trade
duration, gate rate) are the ones that actually test it. Report all of them;
reporting only the one that looks best is specification search.
"""
from __future__ import annotations

import numpy as np

from ..backtest.engine import BacktestResult

__all__ = ["sharpe", "max_drawdown", "false_entry_rate", "trade_durations",
           "summarize", "ANNUALISATION"]

ANNUALISATION = 252.0


def sharpe(pnl: np.ndarray, annualise: bool = True) -> float:
    pnl = np.asarray(pnl, float)
    sd = float(np.std(pnl, ddof=1))
    if sd == 0 or pnl.size < 2:
        return float("nan")
    out = float(np.mean(pnl) / sd)
    return out * np.sqrt(ANNUALISATION) if annualise else out


def max_drawdown(pnl: np.ndarray) -> float:
    """Largest peak-to-trough fall of the cumulative PnL, as a positive number."""
    eq = np.cumsum(np.asarray(pnl, float))
    return float(np.max(np.maximum.accumulate(eq) - eq))


def trade_durations(position: np.ndarray) -> np.ndarray:
    """Holding period of each completed trade, in days."""
    position = np.asarray(position, int)
    out, start, prev = [], None, 0
    for t, p in enumerate(position):
        if p != prev:
            if prev != 0 and start is not None:
                out.append(t - start)
            start = t if p != 0 else None
            prev = p
    return np.array(out, dtype=float)


def false_entry_rate(result: BacktestResult, k: float, s_hat: np.ndarray) -> float:
    """Fraction of entries that moved to |x| = k*s against us instead of reverting.

    `k` must be fixed in advance and applied identically to every method --
    tuning the stop-out per method would let a method pick the definition of its
    own failures. `s_hat` is the per-day stationary sd estimate used for scaling.
    """
    pos = result.position
    entries = np.flatnonzero(np.diff(pos, prepend=0) != 0)
    if entries.size == 0:
        return float("nan")
    stopped = 0
    for i in entries:
        if pos[i] == 0:
            continue
        # Walk forward until flat; did the spread hit the stop first?
        j = i
        while j < len(pos) and pos[j] == pos[i]:
            j += 1
        seg = result.threshold[i:j]
        if seg.size and np.nanmax(np.abs(seg)) > k * np.nanmean(s_hat[i:j] if s_hat.size else np.nan):
            stopped += 1
    return stopped / max(entries.size, 1)


def summarize(result: BacktestResult) -> dict:
    """One row per (estimator, rule) for the comparison table."""
    dur = trade_durations(result.position)
    gated = sum(1 for r in result.reason if r.endswith("_gate"))
    return {
        "estimator": result.meta.get("estimator"),
        "rule": result.meta.get("rule"),
        "sharpe": sharpe(result.pnl),
        "total_pnl": float(np.sum(result.pnl)),
        "max_drawdown": max_drawdown(result.pnl),
        "n_trades": result.n_trades,
        "median_duration": float(np.median(dur)) if dur.size else float("nan"),
        "total_cost": float(np.sum(result.costs)),
        "gate_rate": gated / max(len(result.reason), 1),
        "time_in_market": float(np.mean(result.position != 0)),
        "mean_nsr": float(np.nanmean(result.nsr)) if np.any(~np.isnan(result.nsr)) else float("nan"),
    }
