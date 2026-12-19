import numpy as np
import pytest

from project import models as M


def test_m_star_three_ways():
    g = np.linspace(1e-4, 6, 200_001)
    for c in (0.02, 0.1, 0.5, 1.0):
        bf = g[np.argmax(np.where(2 * g > c, M.rate(g, 0.03, 1.0, c), -np.inf))]
        assert abs(M.m_star_foc(1.0, c) - bf) < 1e-3 and abs(float(M.m_star(1.0, c)) - bf) < 1e-3


def test_m_star_scales_with_s_and_ignores_kappa():
    assert abs(M.m_star_foc(2.0, 0.2) - 2 * M.m_star_foc(1.0, 0.1)) < 1e-9
    g = np.linspace(1e-4, 6, 100_001)
    a, b = (g[np.argmax(np.where(2 * g > 0.1, M.rate(g, k, 1.0, 0.1), -np.inf))] for k in (0.01, 0.2))
    assert a == b


def test_cycle_time_formula_matches_fine_simulation():
    k = np.log(2) / 20; T = M.cycle_times(k, 1.0, 0.5, 0.0025, 3000, 1)
    assert abs(T.mean() / M.expected_cycle_time(0.5, k, 1.0) - 1) < 4 * T.std() / np.sqrt(3000) / T.mean() + 0.01


def test_mle_and_posterior_recover_ou():
    rng = np.random.default_rng(0); x = M.simulate_ou(5000, np.log(2) / 10, 2.0, rng, mu=5.0)
    k, s, mu = M.ou_mle(x); assert abs(np.log(2) / k - 10) < 2 and abs(s - 2) < 0.2 and abs(mu - 5) < 0.3
    _kd, _sd, md = M.posterior_draws(x[:500], 400, rng); assert np.quantile(md, 0.02) < 5 < np.quantile(md, 0.98)


def test_bertram_variance_matches_simulation():
    k = np.log(2) / 20
    T = M.cycle_times(k, 1.0, 0.5, 0.0025, 4000, 2)
    assert abs(np.sqrt(M.bertram_variance(-0.5, 0.5)) / k / T.std() - 1) < 0.05


def test_bertram_tables_reproduce():
    """Rows of Bertram's Tables 1 and 2 (alpha 180.967, eta 0.1538) to the printed precision."""
    al, eta = 180.9670, 0.1538
    a = M.optimal_entry(0.001, al, eta)
    assert round(a, 7) == -0.0047152 and round(M.return_mean(a, -a, 0.001, al, eta), 5) == 0.49236
    assert round(M.optimal_entry_approx(0.002, al, eta), 7) == -0.0063549
    a = M.optimal_sharpe_entry(0.001, 0.005, al, eta)
    assert round(a, 7) == -0.0083134 and round(M.sharpe(a, -a, 0.001, 0.005, al, eta), 4) == 6.0371
    assert round(M.return_var(a, -a, 0.001, al, eta), 7) == 0.0026159


def test_return_mean_is_the_rate_for_symmetric_bands():
    alpha, eta, c = 0.03, 0.2, 0.05
    s = eta / np.sqrt(2 * alpha)
    assert np.isclose(M.return_mean(-0.4, 0.4, c, alpha, eta), M.rate(0.4, alpha, s, c))
    for m in (0.1, 0.4, 1.0):        # the paper's E[T] (eq. 9, asymmetric form) = the symmetric form used everywhere else
        assert np.isclose(M.trade_length_mean(-m, m, alpha, eta), M.expected_cycle_time(m, alpha, s), rtol=1e-12)


# ---- restored from the checkpoint's tests/test_core.py (commit 3e0ca1c), ported from ouspread to project.models ----

@pytest.mark.parametrize("s,c,expected", [(0.02, 0.003, 0.012479), (0.01, 0.001, 0.005417),
                                          (0.03, 0.006, 0.020718), (0.02, 0.012, 0.020668)])
def test_m_star_known_values_and_table(s, c, expected):
    """Regression values of the first-order condition; the fast table m_star agrees with the exact root to 0.1%."""
    exact = M.m_star_foc(s, c)
    assert exact == pytest.approx(expected, rel=1e-4)
    assert abs(float(M.m_star(s, c)) - exact) / exact < 1e-3


def test_m_star_maximises_the_rate():
    """m* is the argmax of the objective it claims to maximise (Bertram's return per unit time)."""
    s, c, kappa = 0.02, 0.003, 0.05
    m = float(M.m_star(s, c))
    grid = np.linspace(c / 2 + 1e-6, 5 * s, 4000)
    assert M.rate(m, kappa, s, c) >= M.rate(grid, kappa, s, c).max() * (1 - 1e-6)


def test_m_star_grows_with_cost():
    ms = [float(M.m_star(0.02, c)) for c in [0.0005, 0.003, 0.01, 0.03]]
    assert (np.diff(ms) > 0).all()


def test_simulation_is_stationary_with_the_right_autocorrelation():
    """Simulated paths have the stationary sd they were asked for, mean 0, and lag-1 autocorrelation exp(-kappa)."""
    kappa = np.log(2) / 20
    y = M.simulate_ou(200_000, kappa, 0.02, np.random.default_rng(0))
    assert np.std(y) == pytest.approx(0.02, rel=0.03)
    assert np.mean(y) == pytest.approx(0.0, abs=0.002)
    assert np.corrcoef(y[:-1], y[1:])[0, 1] == pytest.approx(np.exp(-kappa), abs=0.01)
