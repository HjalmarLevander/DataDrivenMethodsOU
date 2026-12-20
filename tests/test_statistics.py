"""The statistics behind the deck: the Sharpe interval, the Sharpe difference, the break-even cost and the drawdowns."""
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


def test_sharpe_difference_of_a_book_with_itself_is_zero():
    """Each book is resampled on its own, so a book against itself differs by 0, with an interval on both sides."""
    r = pd.Series(np.random.default_rng(1).normal(0.001, 0.01, 1000))
    d, lo, hi = E.sharpe_difference(r, r)
    assert d == 0.0 and lo < 0 < hi


def test_paired_sharpe_of_a_book_with_itself_is_zero():
    """Resampling the same blocks of both books, a book against itself differs by exactly 0 in every resample."""
    r = pd.Series(np.random.default_rng(1).normal(0.001, 0.01, 1000))
    assert E.paired_sharpe(r, r) == (0.0, 0.0, 0.0)


def test_break_even_interpolates_and_extrapolates():
    assert E.break_even([0, 1, 2, 3], [1.5, 1.0, 0.5, -0.5]) == (2.5, False)
    t, extra = E.break_even([0, 1, 2, 3], [2.0, 1.6, 1.2, 0.8])
    assert np.isclose(t, 5.0) and extra
    assert E.break_even([0, 1], [-0.2, -0.5]) == (0.0, False)


def test_drawdown_in_runs_from_the_window_high_and_measures_depth_from_the_book_high():
    """Equity: a high of 120 in December, a lower high of 118 in January, a low of 96 in June. In a window from
    January the drawdown runs from the 118 close to the low, and its depth is measured from 120: -20%. A window that
    holds the December high starts there."""
    i = pd.to_datetime(["2020-11-02", "2020-12-01", "2020-12-15", "2021-01-15", "2021-03-01", "2021-06-01", "2021-09-01"])
    eq = pd.Series([100, 120, 110, 118, 105, 96, 115.0], i)
    start, low, depth = E.drawdown_in(eq, "2021-01-01", "2021-12-31")
    assert (start, low) == (i[3], i[5]) and np.isclose(depth, -0.2)
    assert E.drawdown_in(eq, "2020-11-01", "2021-12-31")[:2] == (i[1], i[5])


def test_sharpe_difference_detects_a_large_real_difference():
    """Restored from the checkpoint (ledoit_wolf_sharpe_test, now sharpe_difference): a book with annual Sharpe about 3
    against one with 0 over 8 years: the 90% interval of the difference excludes 0."""
    rng = np.random.default_rng(0)
    i = pd.bdate_range("2018-01-01", periods=2000)
    good, bad = pd.Series(rng.normal(0.002, 0.01, 2000), i), pd.Series(rng.normal(0.0, 0.01, 2000), i)
    d, lo, hi = E.sharpe_difference(good, bad)
    assert lo > 0 and lo < d < hi
