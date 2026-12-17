"""The statistics behind the deck: the Sharpe interval, the break-even cost and the drawdown episodes."""
import numpy as np
import pandas as pd

from project import evaluation as E


def test_sharpe_ci_covers_the_truth_with_the_right_width():
    """Daily returns with annual Sharpe 1 over 8 years: the 90% interval holds the point estimate and 1, and is about
    2 x 1.645 / sqrt(8) wide (iid returns, so blocks change little)."""
    r = np.random.default_rng(0).normal(1 / np.sqrt(252), 1, 8 * 252)
    lo, hi = E.sharpe_ci(r)
    point = r.mean() / r.std() * np.sqrt(252)
    assert lo < point < hi and lo < 1 < hi
    assert abs((hi - lo) - 2 * 1.645 / np.sqrt(8)) < 0.25


def test_paired_sharpe_of_a_book_with_itself_is_zero():
    r = pd.Series(np.random.default_rng(1).normal(0.001, 0.01, 1000))
    assert E.paired_sharpe(r, r) == (0.0, 0.0, 0.0)


def test_break_even_interpolates_and_extrapolates():
    assert E.break_even([0, 1, 2, 3], [1.5, 1.0, 0.5, -0.5]) == (2.5, False)
    t, extra = E.break_even([0, 1, 2, 3], [2.0, 1.6, 1.2, 0.8])
    assert np.isclose(t, 5.0) and extra
    assert E.break_even([0, 1], [-0.2, -0.5]) == (0.0, False)


def test_episodes_finds_the_two_deepest_separate_drawdowns():
    """Equity: up, -20% dip, recovery to a new high, -10% dip, recovery, a -5% dip. The two episodes are the 20% and the
    10% dips, each measured from its own running peak."""
    eq = pd.Series([100, 110, 88, 100, 120, 130, 117, 135, 140, 133, 145.0],
                   pd.date_range("2020-01-01", periods=11))
    (p1, t1, d1), (p2, t2, d2) = E.episodes(eq)
    assert (p1, t1) == (eq.index[1], eq.index[2]) and np.isclose(d1, -0.2)
    assert (p2, t2) == (eq.index[5], eq.index[6]) and np.isclose(d2, -0.1)
