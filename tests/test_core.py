"""Tests for the validated maths. These must never be allowed to fail.

Everything downstream assumes core/ is correct, so these tests are the
foundation the rest of the project stands on.
"""
import numpy as np
import pytest

from project import models
from ouspread.core import bertram, ou


class TestOneImplementation:
    """The Bertram formulas must exist once. `scripts/03_replicate.py` is graded against
    project.models; if ouspread grows its own copy, the tests check one implementation
    while the replication runs the other and nothing catches the drift."""

    @pytest.mark.parametrize("name,origin", [("m_star", "m_star"), ("rate", "rate"),
                                             ("mean_round_trip_time", "expected_cycle_time"),
                                             ("bertram_signal", "bertram_signal")])
    def test_reexports_project_models(self, name, origin):
        assert getattr(bertram, name) is getattr(models, origin)

    def test_exact_solver_is_the_same_root_find(self):
        for s, c in [(0.02, 0.003), (0.01, 0.001), (0.03, 0.006)]:
            assert bertram.m_star_exact(s, c) == pytest.approx(models.m_star_foc(s, c), rel=1e-12)


class TestBertramSignal:
    """The one place the rule is stated: below -m* buy, above +m* sell, inside do nothing."""

    def test_action_matches_the_band(self):
        s, c = 1.0, 0.05
        m = float(models.m_star(s, c))
        assert models.bertram_signal(-m - 1e-9, s, c)["action"] == "LONG"
        assert models.bertram_signal(m + 1e-9, s, c)["action"] == "SHORT"
        assert models.bertram_signal(0.0, s, c)["action"] == "FLAT"
        assert models.bertram_signal(0.99 * m, s, c)["action"] == "FLAT"

    def test_acts_on_the_deviation_not_the_level(self):
        s, c, mu = 1.0, 0.05, 40.0
        m = float(models.m_star(s, c))
        assert models.bertram_signal(mu - m - 1e-9, s, c, mu=mu)["action"] == "LONG"
        assert models.bertram_signal(mu, s, c, mu=mu)["action"] == "FLAT"

    def test_kappa_does_not_move_the_band(self):
        """Bertram's structural fact: kappa rescales time, not the entry."""
        a = models.bertram_signal(0.3, 1.0, 0.05, kappa=np.log(2) / 5)
        b = models.bertram_signal(0.3, 1.0, 0.05, kappa=np.log(2) / 200)
        assert a["m_star"] == pytest.approx(b["m_star"], rel=1e-12)
        assert a["action"] == b["action"]
        assert a["expected_cycle_time"] < b["expected_cycle_time"]


class TestBertramThreshold:
    @pytest.mark.parametrize("s,c", [(0.02, 0.003), (0.01, 0.001),
                                     (0.03, 0.006), (0.02, 0.012)])
    def test_table_matches_exact_solver(self, s, c):
        """The fast interpolation table must agree with the Brent root-find."""
        fast = float(bertram.m_star(s, c))
        exact = bertram.m_star_exact(s, c)
        assert abs(fast - exact) / exact < 1e-3

    def test_known_values(self):
        """Regression values from the derivation note (docs/derivation_m_star.md)."""
        for s, c, expected in [(0.02, 0.003, 0.012479), (0.01, 0.001, 0.005417),
                               (0.03, 0.006, 0.020718), (0.02, 0.012, 0.020668)]:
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

    def test_threshold_scales_with_s(self):
        """At zero cost m* is exactly proportional to s."""
        r = bertram.m_star(0.04, 1e-9) / bertram.m_star(0.02, 1e-9)
        assert r == pytest.approx(2.0, rel=1e-3)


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
