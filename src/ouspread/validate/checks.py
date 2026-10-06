"""Data testing: does this series mean what we think it means?

Run these BEFORE any backtest on a new series. Each check exists because it
catches a specific way this project could produce a confident wrong answer, and
each returns a `Check` with a verdict rather than printing, so they can be run
as a gate in CI or in a notebook.

The order matters. A series that fails `no_roll_artifacts` should not be
backtested at all; a series that fails `reverts_more_than_null` can be
backtested, but any positive result from it is suspect.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

__all__ = ["Check", "no_gaps", "no_roll_artifacts", "reverts_more_than_null",
           "stationarity", "run_all"]


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    detail: str
    stats: dict


def no_gaps(dates: np.ndarray, max_gap_days: int = 5) -> Check:
    """Flag suspiciously long holes in the series.

    A silent multi-week gap usually means a contract was dropped rather than
    rolled, and the price difference across the hole is not tradable.
    """
    if dates.size < 2:
        return Check("no_gaps", False, "fewer than two observations", {})
    gaps = np.diff(dates.astype("datetime64[D]").astype(int)) if dates.dtype.kind == "M" else np.diff(dates)
    worst = int(gaps.max())
    ok = worst <= max_gap_days
    return Check("no_gaps", ok, f"largest gap {worst} days (limit {max_gap_days})",
                 {"max_gap": worst, "n_gaps_over": int((gaps > max_gap_days).sum())})


def no_roll_artifacts(spread: np.ndarray, roll_mask: np.ndarray,
                      z_limit: float = 4.0) -> Check:
    """Are daily moves on roll days abnormally large?

    This is THE check. If roll-day moves are outliers, the series is carrying
    splice jumps and any mean-reversion signal in it is partly fake. Compares
    the distribution of |return| on roll days against non-roll days.
    """
    r = np.diff(spread)
    m = roll_mask[1:].astype(bool)
    if m.sum() == 0:
        return Check("no_roll_artifacts", True, "no rolls in sample", {"n_rolls": 0})
    non = np.abs(r[~m])
    roll = np.abs(r[m])
    z = (roll.mean() - non.mean()) / (non.std(ddof=1) / np.sqrt(max(roll.size, 1)))
    ok = abs(z) < z_limit
    return Check(
        "no_roll_artifacts", ok,
        f"roll-day |move| is {roll.mean() / max(non.mean(), 1e-12):.2f}x normal (z={z:.2f})",
        {"z": float(z), "n_rolls": int(m.sum()),
         "roll_mean_abs": float(roll.mean()), "other_mean_abs": float(non.mean())},
    )


def reverts_more_than_null(spread: np.ndarray, window: int = 252,
                           n_null: int = 2000, seed: int = 0) -> Check:
    """Does this series revert faster than a random walk fitted the same way?

    Window-demeaning a pure random walk produces a finite apparent half-life --
    on a 252-day window the median comes out in the tens of days. So a half-life
    of "about 40 days" is not evidence of anything. This check simulates the null
    under the SAME window and estimator and reports the percentile of the real
    series within it. Below the 5th percentile is the bar.

    KNOWN POWER LIMIT (measured, see tests/test_validate.py): on a 252-day
    window this check detects true half-lives up to about 8 days and is
    essentially blind beyond 15. A 30-day-half-life OU sits around the 27th
    percentile of the null -- indistinguishable from no reversion at all.

    Since the spreads this project cares about have half-lives of roughly 20-40
    days, PASSING this check is strong evidence and FAILING it is weak evidence.
    Do not read a failure as proof that a spread does not revert; read it as
    "this window cannot tell", and go find a longer sample or an economic reason.
    """
    from ..models.mle.plugin import _ar1_fit

    rng = np.random.default_rng(seed)
    y = np.asarray(spread, float)
    if y.size < window:
        return Check("reverts_more_than_null", False, "series shorter than window", {})

    w = y[-window:]
    k_obs, _ = _ar1_fit(w - w.mean(), bias_correct=False)
    hl_obs = np.log(2.0) / k_obs

    sd = float(np.std(np.diff(w)))
    null = np.empty(n_null)
    for i in range(n_null):
        rw = np.cumsum(rng.normal(0.0, sd, window))
        k, _ = _ar1_fit(rw - rw.mean(), bias_correct=False)
        null[i] = np.log(2.0) / k

    pct = float((null < hl_obs).mean() * 100.0)
    ok = pct < 5.0
    return Check(
        "reverts_more_than_null", ok,
        f"half-life {hl_obs:.1f}d sits at the {pct:.1f}th percentile of the "
        f"random-walk null (median null {np.median(null):.1f}d); need < 5th",
        {"half_life": float(hl_obs), "null_median": float(np.median(null)),
         "percentile": pct},
    )


def stationarity(spread: np.ndarray) -> Check:
    """Augmented Dickey-Fuller, reported but NOT treated as decisive.

    ADF has low power against a near-unit-root alternative at these sample
    sizes, so failing to reject is weak evidence and rejecting is not proof of
    a tradable edge. It is here for completeness; `reverts_more_than_null` is
    the check that should drive decisions.
    """
    try:
        from statsmodels.tsa.stattools import adfuller
    except ImportError:
        return Check("stationarity", True, "statsmodels not installed; skipped", {})
    stat, p, *_ = adfuller(np.asarray(spread, float), autolag="AIC")
    return Check("stationarity", p < 0.05, f"ADF p = {p:.4f} (low power; advisory only)",
                 {"adf_stat": float(stat), "p_value": float(p)})


def run_all(spread: np.ndarray, dates: np.ndarray | None = None,
            roll_mask: np.ndarray | None = None) -> list[Check]:
    """Run every applicable check. Print the result before trusting a series."""
    checks = [reverts_more_than_null(spread), stationarity(spread)]
    if dates is not None:
        checks.insert(0, no_gaps(dates))
    if roll_mask is not None:
        checks.insert(0, no_roll_artifacts(spread, roll_mask))
    return checks
