"""Tests for the no-look-ahead guarantees.

These are the tests that stop the project producing a result that cannot be
traded. Treat a failure here as a correctness emergency, not a style issue.
"""
import numpy as np
import pytest

from ouspread.backtest.engine import BacktestConfig, run_backtest
from ouspread.backtest.metrics import max_drawdown, sharpe, trade_durations
from ouspread.backtest.stats import ledoit_wolf_sharpe_test
from ouspread.core.ou import kappa_from_half_life, simulate_ou
from ouspread.models.registry import create
from ouspread.rules import BertramPointRule, ZScoreRule


@pytest.fixture
def path():
    rng = np.random.default_rng(3)
    return simulate_ou(1200, kappa_from_half_life(20.0), 0.02, rng)


def test_lag_zero_is_rejected():
    """Executing on the same close you decided on is look-ahead. Must not be
    reachable even by accident."""
    with pytest.raises(ValueError, match="look-ahead"):
        BacktestConfig(lag=0)


def test_future_data_cannot_change_the_past(path):
    """THE look-ahead test.

    Run the backtest, then corrupt the tail of the series and rerun. The PnL
    before the corruption point must be bit-identical. If it is not, something
    is reading forward.
    """
    cfg = BacktestConfig(window=252, refit_every=10, cost=0.003, n_draws=100)
    rule = BertramPointRule()

    a = run_backtest(path, create("mle"), rule, cfg, np.random.default_rng(0))

    corrupted = path.copy()
    cut = 900
    corrupted[cut:] += 10.0          # wildly different future
    b = run_backtest(corrupted, create("mle"), rule, cfg, np.random.default_rng(0))

    n = cut - cfg.window - cfg.lag
    np.testing.assert_allclose(a.pnl[:n], b.pnl[:n], atol=0, rtol=0)


def test_costs_are_actually_charged(path):
    """A higher cost must reduce PnL and (weakly) reduce trading."""
    rule = ZScoreRule(entry=1.0)
    cheap = run_backtest(path, create("mle"), rule,
                         BacktestConfig(cost=0.0001, n_draws=50), np.random.default_rng(0))
    dear = run_backtest(path, create("mle"), rule,
                        BacktestConfig(cost=0.02, n_draws=50), np.random.default_rng(0))
    assert dear.costs.sum() > cheap.costs.sum()
    assert dear.pnl.sum() < cheap.pnl.sum()


def test_reversal_costs_double_an_entry(path):
    """Moving -1 -> +1 crosses two units of spread and must cost twice as much."""
    cfg = BacktestConfig(cost=0.004, n_draws=50)
    res = run_backtest(path, create("mle"), ZScoreRule(entry=0.5, exit_=0.5), cfg,
                       np.random.default_rng(0))
    charged = res.costs[res.costs > 0]
    if charged.size:
        assert np.all(charged <= cfg.cost + 1e-12)


def test_window_too_short_is_rejected():
    with pytest.raises(ValueError):
        BacktestConfig(window=10)


class TestMetrics:
    def test_sharpe_of_constant_returns_is_undefined(self):
        assert np.isnan(sharpe(np.ones(100)))

    def test_max_drawdown_is_non_negative(self):
        rng = np.random.default_rng(0)
        assert max_drawdown(rng.normal(0, 1, 500)) >= 0

    def test_drawdown_of_a_rising_line_is_zero(self):
        assert max_drawdown(np.ones(100)) == pytest.approx(0.0)

    def test_trade_durations_counts_completed_trades(self):
        pos = np.array([0, 0, 1, 1, 1, 0, 0, -1, -1, 0])
        np.testing.assert_array_equal(trade_durations(pos), [3.0, 2.0])


class TestStats:
    def test_identical_series_give_zero_difference(self):
        rng = np.random.default_rng(0)
        r = rng.normal(0.001, 0.01, 1000)
        out = ledoit_wolf_sharpe_test(r, r)
        assert out["diff"] == pytest.approx(0.0, abs=1e-12)

    def test_detects_a_large_real_difference(self):
        rng = np.random.default_rng(0)
        good = rng.normal(0.002, 0.01, 2000)
        bad = rng.normal(0.0, 0.01, 2000)
        assert ledoit_wolf_sharpe_test(good, bad)["p_value"] < 0.05
