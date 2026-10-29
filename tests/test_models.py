"""Contract tests every model must satisfy.

These run against EVERY registered model automatically, so a new estimator is
checked for interface compliance the moment it is registered. Stubs are skipped
rather than failed -- an unimplemented model should not break the suite, but it
must not silently pass either.
"""
import numpy as np
import pytest

from ouspread.core.ou import kappa_from_half_life, simulate_ou
from ouspread.models.base import Posterior, point_posterior
from ouspread.models.registry import available, create


@pytest.fixture
def ou_window():
    rng = np.random.default_rng(42)
    return simulate_ou(500, kappa_from_half_life(20.0), 0.02, rng)


@pytest.mark.parametrize("name", available())
def test_model_satisfies_the_contract(name, ou_window):
    """Every registered model returns a valid Posterior from fit()."""
    est = create(name, n_draws=200)
    rng = np.random.default_rng(0)
    try:
        post = est.fit(ou_window - ou_window.mean(), rng)
    except NotImplementedError:
        pytest.skip(f"{name} is a stub")
    assert isinstance(post, Posterior)
    assert post.n_draws > 0
    assert np.all(post.kappa > 0) and np.all(post.s > 0)
    assert isinstance(est.diagnostics(), dict)


@pytest.mark.parametrize("name", available())
def test_model_recovers_truth(name, ou_window):
    """Sanity, not precision: the estimate must be in the right ballpark.

    Loose tolerances on purpose -- this catches sign errors, scale errors and
    parameterisation mix-ups, not estimator quality. Quality is measured in
    simulate/study.py, where it can be compared across models.
    """
    est = create(name, n_draws=500)
    rng = np.random.default_rng(0)
    try:
        post = est.fit(ou_window - ou_window.mean(), rng)
    except NotImplementedError:
        pytest.skip(f"{name} is a stub")
    # Medians, not means: with a free centre (mcmc) the half-life posterior has a long right tail up to the 2000-day prior
    # limit, so its mean is not a ballpark summary (one 500-day window: median 35d, mean 136d, truth 20d).
    assert 0.3 < np.median(post.s) / 0.02 < 3.0
    assert 0.2 < np.median(np.log(2) / post.kappa) / 20.0 < 5.0


class TestPosterior:
    def test_point_posterior_has_zero_nsr(self):
        """A point estimate cannot express threshold uncertainty. By construction."""
        p = point_posterior(0.035, 0.02)
        assert p.is_degenerate
        assert p.nsr(0.003) == pytest.approx(0.0)

    def test_nsr_is_positive_for_a_real_posterior(self):
        rng = np.random.default_rng(0)
        p = Posterior(kappa=rng.lognormal(np.log(0.035), 0.3, 1000),
                      s=rng.lognormal(np.log(0.02), 0.2, 1000))
        assert p.nsr(0.003) > 0.05

    def test_rejects_invalid_parameters(self):
        with pytest.raises(ValueError):
            Posterior(kappa=np.array([-1.0]), s=np.array([0.02]))
        with pytest.raises(ValueError):
            Posterior(kappa=np.array([0.1, 0.2]), s=np.array([0.02]))

    def test_m_star_draws_are_vectorised(self):
        rng = np.random.default_rng(0)
        p = Posterior(kappa=rng.lognormal(np.log(0.035), 0.3, 100),
                      s=rng.lognormal(np.log(0.02), 0.2, 100))
        assert p.m_star_draws(0.003).shape == (100,)


class TestBiasCorrection:
    def test_corrected_phi_exceeds_uncorrected(self):
        """The whole point of the correction: it raises phi, lengthening the
        half-life, counteracting the known downward OLS bias."""
        from ouspread.models.mle.plugin import _ar1_fit
        rng = np.random.default_rng(7)
        y = simulate_ou(120, kappa_from_half_life(40.0), 0.02, rng)
        k_raw, _ = _ar1_fit(y - y.mean(), bias_correct=False)
        k_bc, _ = _ar1_fit(y - y.mean(), bias_correct=True)
        assert k_bc < k_raw
