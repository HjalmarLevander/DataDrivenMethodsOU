"""Tests for the no-look-ahead guarantees.

These are the tests that stop the project producing a result that cannot be
traded. Treat a failure here as a correctness emergency, not a style issue.
"""
import numpy as np
import pytest

from ouspread.backtest import BacktestConfig, run_backtest
from ouspread.backtest.metrics import max_drawdown, sharpe, trade_durations
from ouspread.backtest.stats import ledoit_wolf_sharpe_test
from ouspread.core.bertram import m_star, rate
from ouspread.core.ou import kappa_from_half_life, simulate_ou
from ouspread.models.base import Estimator, point_posterior
from ouspread.models.registry import create
from ouspread.rules import BertramRule, Decision, Rule, ZScoreRule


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
    rule = BertramRule()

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


class Script(Rule):
    """Plays a fixed list of targets, one per day, to test the engine's mechanics exactly."""
    name = "script"
    def __init__(self, targets): self.targets, self.i = targets, -1
    def decide(self, x, post, c, position):
        self.i += 1
        return Decision(self.targets[min(self.i, len(self.targets) - 1)], 0.0, "script")


def test_orders_fill_one_day_later_and_costs_scale_with_size(path):
    """Entry costs c/2, a reversal costs c, and nothing fills on the day it is decided."""
    cfg = BacktestConfig(window=252, cost=0.004, n_draws=10)
    r = run_backtest(path, create("mle"), Script([1, 1, -1, -1, 0]), cfg, np.random.default_rng(0))
    assert list(r.position[:6]) == [0, 1, 1, -1, -1, 0]
    assert list(np.round(r.costs[:6], 6)) == [0, 0.002, 0, 0.004, 0, 0.002]


def test_oracle_earns_the_theoretical_rate():
    """With the true parameters the engine + rule must earn about what Bertram's formula says.

    core.bertram.rate is the long-only cycle a->m->a; this rule trades both directions, so ~2x it. The
    first engine failed this badly (4x too many trades, stale position); this is the test that catches it.
    """
    k, s, c = kappa_from_half_life(20.0), 0.02, 0.003

    class Oracle(Estimator):
        def fit(self, y, rng): return point_posterior(k, s)

    y = simulate_ou(40_000, k, s, np.random.default_rng(0))
    r = run_backtest(y, Oracle(), BertramRule(), BacktestConfig(window=2000, refit_every=1000, cost=c), np.random.default_rng(0))
    assert 1.6 < r.pnl.mean() / rate(float(m_star(s, c)), k, s, c) < 2.1
    assert np.median(np.diff(np.flatnonzero(np.diff(r.position) != 0))) > 20      # no flicker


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


def test_gate_vetoes_opening_but_never_traps_a_position():
    post, c = point_posterior(kappa_from_half_life(20.0), 0.02), 0.003
    m = float(m_star(0.02, c))
    shut, rule = (lambda p, c: False), None
    rule = BertramRule(gate=shut, name="g")
    assert rule.decide(-1.1 * m, post, c, 0).target == 0            # flat, signal to buy, gate shut: stay flat
    assert rule.decide(0.0, post, c, +1).target == +1               # holding in between: gate is not consulted
    assert rule.decide(1.1 * m, post, c, +1).target == 0            # reversal point: close the old leg, do not open the new
    assert BertramRule().decide(1.1 * m, post, c, +1).target == -1  # ungated: reverse


def test_close_and_stop_options():
    post, c = point_posterior(kappa_from_half_life(20.0), 0.02), 0.003
    m = float(m_star(0.02, c))
    shut = BertramRule(gate=lambda p, c: False, name="g", close=True)
    assert shut.decide(0.0, post, c, +1).target == 0               # a failed gate that may close shuts an open leg
    stop = BertramRule(stop=3.0)
    assert stop.decide(-3.1 * 0.02, post, c, +1).target == 0       # stopped out ...
    assert stop.decide(-3.1 * 0.02, post, c, 0).target == 0        # ... and no entry beyond the stop
    assert stop.decide(-2.9 * 0.02, post, c, 0).target == +1       # but an entry inside it is fine
