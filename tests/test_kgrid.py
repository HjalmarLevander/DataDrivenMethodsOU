"""The noise-aware posterior must find observation noise when it is there, and be fooled without it."""
import numpy as np

from ouspread.core.ou import kappa_from_half_life, simulate_ou
from ouspread.models.registry import create


def _noisy(nf, n=800, seed=0):
    rng = np.random.default_rng(seed)
    y = simulate_ou(n, kappa_from_half_life(20.0), 0.02, rng) + rng.normal(0, nf * 0.02, n)
    return y - y.mean(), rng


def test_recovers_noise_ratio_and_half_life():
    y, rng = _noisy(0.5)
    est = create("kgrid", n_draws=300); p = est.fit(y, rng)
    assert 0.25 < est.diagnostics()["noise_ratio"] < 0.9                  # truth D/s = 0.5
    assert 10 < np.median(np.log(2) / p.kappa) < 40                       # truth 20d


def test_without_the_noise_term_it_is_fooled():
    """Same grid, same prior, D pinned to 0: the noise reads as fast reversion (plain AR(1) says ~2-3 days)."""
    y, rng = _noisy(0.5)
    assert np.median(np.log(2) / create("kgrid0", n_draws=300).fit(y, rng).kappa) < 6


def test_random_walk_puts_mass_on_very_long_half_lives():
    """The old grid stopped at ~173 days and could never say 'random walk'."""
    rng = np.random.default_rng(1)
    y = np.cumsum(rng.normal(0, 0.005, 400)); y -= y.mean()
    assert np.mean(np.log(2) / create("kgrid", n_draws=500).fit(y, rng).kappa > 150) > 0.3
