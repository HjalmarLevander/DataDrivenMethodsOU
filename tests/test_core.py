"""Tests for the validated maths. These must never be allowed to fail.

Everything downstream assumes core/ is correct, so these tests are the
foundation the rest of the project stands on.
"""

import numpy as np
import pytest

from ouspread.core import bertram, ou


class TestBertramThreshold:
    @pytest.mark.parametrize("s,c", [(0.02, 0.003), (0.01, 0.001), (0.03, 0.006), (0.02, 0.012)])
    def test_table_matches_exact_solver(self, s, c):
        """The fast interpolation table must agree with the Brent root-find."""
        fast = float(bertram.m_star(s, c))
        exact = bertram.m_star_exact(s, c)
        assert abs(fast - exact) / exact < 1e-3

    def test_known_values(self):
        """Regression values from the derivation note (docs/derivation_m_star.md)."""
        for s, c, expected in [
            (0.02, 0.003, 0.012479),
            (0.01, 0.001, 0.005417),
            (0.03, 0.006, 0.020718),
            (0.02, 0.012, 0.020668),
        ]:
            assert bertram.m_star_exact(s, c) == pytest.approx(expected, rel=1e-4)

    def test_depends_on_kappa_only_through_s(self):
        """THE structural claim. m* must be identical for any kappa at fixed s.

        If this fails, the entire argument of the proposal is wrong.
        """
        s, c = 0.02, 0.003
        m = bertram.m_star(s, c)
        for kappa in [0.01, 0.05, 0.2, 0.9]:
            sigma = ou.sigma_from_s(s, kappa)
            s_back = sigma / np.sqrt(2 * kappa)
            assert bertram.m_star(s_back, c) == pytest.approx(m, rel=1e-12)

    def test_maximises_the_rate(self):
        """m* must actually be the argmax of the objective it claims to maximise."""
        s, c, kappa = 0.02, 0.003, 0.05
        m = float(bertram.m_star(s, c))
        best = bertram.rate(m, kappa, s, c)
        grid = np.linspace(c / 2 + 1e-6, 5 * s, 4000)
        assert best >= bertram.rate(grid, kappa, s, c).max() * (1 - 1e-6)

    def test_threshold_grows_with_cost(self):
        ms = [float(bertram.m_star(0.02, c)) for c in [0.0005, 0.003, 0.01, 0.03]]
        assert all(b > a for a, b in zip(ms, ms[1:]))

    def test_threshold_scales_when_price_and_cost_units_change(self):
        """Changing monetary units scales BOTH s and c by the same factor."""
        for cost in (1e-9, 0.003):
            assert bertram.m_star(0.04, 2 * cost) == pytest.approx(
                2 * bertram.m_star(0.02, cost), rel=1e-10
            )

    def test_small_positive_cost_has_the_correct_cube_root_limit(self):
        # Fixed nonzero c does not give linear scaling in s; old clipping hid this.
        ratio = bertram.m_star(0.04, 1e-9) / bertram.m_star(0.02, 1e-9)
        assert ratio == pytest.approx(2 ** (2 / 3), rel=1e-3)


class TestOU:
    def test_half_life_roundtrip(self):
        for h in [5.0, 20.0, 60.0]:
            assert ou.half_life(ou.kappa_from_half_life(h)) == pytest.approx(h)

    def test_simulation_is_stationary(self):
        """Simulated paths must have the stationary sd they were asked for."""
        rng = np.random.default_rng(0)
        y = ou.simulate_ou(200_000, ou.kappa_from_half_life(20.0), 0.02, rng)
        assert np.std(y) == pytest.approx(0.02, rel=0.03)
        assert np.mean(y) == pytest.approx(0.0, abs=0.002)

    def test_simulation_has_the_right_autocorrelation(self):
        rng = np.random.default_rng(1)
        kappa = ou.kappa_from_half_life(20.0)
        y = ou.simulate_ou(200_000, kappa, 0.02, rng)
        assert np.corrcoef(y[:-1], y[1:])[0, 1] == pytest.approx(np.exp(-kappa), abs=0.01)

    def test_time_varying_matches_constant(self):
        rng = np.random.default_rng(2)
        k = np.full(50_000, ou.kappa_from_half_life(20.0))
        y = ou.simulate_ou_tv(k, np.full(50_000, 0.02), rng)
        assert np.std(y) == pytest.approx(0.02, rel=0.05)

    def test_decay_weights_newest_is_one(self):
        w = ou.decay_weights(100, halflife=20.0)
        assert w[-1] == pytest.approx(1.0)
        assert w[-21] == pytest.approx(0.5, rel=1e-9)
