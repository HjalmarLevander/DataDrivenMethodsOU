"""Tests for the data-validation battery.

The important one is `test_random_walk_fails_the_reversion_check`: it pins down
the fact that motivates the whole check. Window-demeaning a random walk produces
an apparent half-life that looks like real mean reversion, and the project must
be able to detect that automatically rather than relying on someone remembering.
"""
import numpy as np
import pytest

from ouspread.core.ou import kappa_from_half_life, simulate_ou
from ouspread.validate.checks import (
    no_gaps, no_roll_artifacts, reverts_more_than_null,
)


def test_random_walk_fails_the_reversion_check():
    """A pure random walk must NOT be declared mean-reverting."""
    rng = np.random.default_rng(0)
    rw = np.cumsum(rng.normal(0, 0.01, 600))
    assert not reverts_more_than_null(rw, n_null=400, seed=1).passed


def test_a_fast_reverting_ou_passes_the_reversion_check():
    """A genuinely fast-reverting series must clear the null."""
    rng = np.random.default_rng(0)
    y = simulate_ou(600, kappa_from_half_life(3.0), 0.02, rng)
    assert reverts_more_than_null(y, n_null=400, seed=1).passed


@pytest.mark.parametrize("half_life,max_percentile", [(3.0, 2.0), (5.0, 5.0)])
def test_the_check_has_power_only_for_fast_reversion(half_life, max_percentile):
    """Pins down where this check works -- and, by omission, where it does not.

    Measured power on a 252-day window: a true half-life of 2-5 days lands below
    the 1st percentile of the null, 8 days around the 2nd, 15 days around the
    10th, and 30 days around the 27th. So this check CANNOT distinguish a
    30-day-half-life spread from a random walk at this window length.

    That is not a defect to be tuned away; it is the central difficulty of the
    project. The commodity and equity spreads of interest have half-lives in the
    20-40 day range, exactly where the test is blind. Any claim of mean
    reversion in that range needs a longer window, a stronger prior, or an
    argument from economics -- not this check.
    """
    pcts = []
    for seed in range(5):
        y = simulate_ou(600, kappa_from_half_life(half_life), 0.02,
                        np.random.default_rng(seed))
        pcts.append(reverts_more_than_null(y, n_null=400, seed=1).stats["percentile"])
    assert np.mean(pcts) < max_percentile


def test_the_null_median_half_life_is_tens_of_days():
    """Documents the trap: demeaned random walks look ~40-day mean-reverting.

    The exact number depends on window length and estimator, which is precisely
    why the check simulates the null rather than comparing to a remembered
    constant.
    """
    rng = np.random.default_rng(0)
    rw = np.cumsum(rng.normal(0, 0.01, 600))
    c = reverts_more_than_null(rw, window=252, n_null=600, seed=2)
    assert 15.0 < c.stats["null_median"] < 120.0


def test_roll_artifacts_are_detected():
    """Inject splice jumps on roll days; the check must catch them."""
    rng = np.random.default_rng(0)
    y = simulate_ou(500, kappa_from_half_life(20.0), 0.02, rng)
    roll = np.zeros(500, dtype=bool)
    roll[::25] = True
    y[roll] += 0.25                      # fake roll jumps
    assert not no_roll_artifacts(y, roll).passed


def test_clean_series_has_no_roll_artifacts():
    rng = np.random.default_rng(0)
    y = simulate_ou(500, kappa_from_half_life(20.0), 0.02, rng)
    roll = np.zeros(500, dtype=bool)
    roll[::25] = True
    assert no_roll_artifacts(y, roll).passed


def test_gaps_are_detected():
    d = np.arange(100.0)
    d[50:] += 30
    assert not no_gaps(d, max_gap_days=5).passed
