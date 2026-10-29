import numpy as np
from scipy.stats import multivariate_normal

from ouspread.core.ou import gap_stats, kappa_from_half_life, ou_loglik, simulate_ou
from ouspread.models import moving_centre as mc


def test_r0_is_the_exact_likelihood_with_the_centre_integrated_out():
    """r = 0: the Kalman likelihood equals the exact OU likelihood (stationary first observation) integrated over a flat centre."""
    rng = np.random.default_rng(0); x = 3.0 + simulate_ou(80, kappa_from_half_life(15), 1.3, rng); g = np.ones(80)
    k, s = kappa_from_half_life(15), 1.3; st = gap_stats(x, g)
    mus = np.linspace(x.mean() - 15, x.mean() + 15, 20001)
    ll = ou_loglik(st, k, s, mus) - 0.5 * np.log(2 * np.pi * s * s) - 0.5 * (x[0] - mus) ** 2 / s ** 2
    brute = np.log(np.trapezoid(np.exp(ll - ll.max()), mus)) + ll.max()
    sd = s * np.sqrt(1 - np.exp(-2 * k))
    assert abs(mc.loglik(x, g, np.log(15.0), np.log(sd), 0.0) - brute) < 1e-6


def test_moving_centre_likelihood_matches_dense_gaussian():
    """r > 0, with a session gap: Kalman = log N(X_1:T | X_0) from the model's covariance, centre prior variance -> infinity."""
    rng = np.random.default_rng(1); n, h, s, r = 30, 10.0, 1.0, 2.0
    x = rng.normal(size=n).cumsum() * 0.3; g = np.ones(n); g[7] = 3
    k = kappa_from_half_life(h); tau2 = r * r * s * s / 252; t = np.cumsum(g) - g[0]
    V = 1e6; C = V + tau2 * np.minimum.outer(t, t) + s * s * np.exp(-k * np.abs(np.subtract.outer(t, t)))
    dense = multivariate_normal(np.zeros(n), C).logpdf(x) - multivariate_normal(0, V + s * s).logpdf(x[0])
    sd = s * np.sqrt(1 - np.exp(-2 * k))
    assert abs(mc.loglik(x, g, np.log(h), np.log(sd), r) - dense) < 1e-4


def test_mh_matches_grid():
    rng = np.random.default_rng(2); x = simulate_ou(252, kappa_from_half_life(30), 1.0, rng) + np.linspace(0, 1, 252)
    p = mc.posterior(x); z = mc.mh(x, iters=30000, warm=3000, rng=rng)
    gh = np.repeat(p["logh"], p["w"].shape[1]); gw = p["w"].ravel(); gr = np.tile(p["r"], p["w"].shape[0])
    o = np.argsort(gh); med = gh[o][np.searchsorted(np.cumsum(gw[o]), 0.5)]
    assert abs(np.median(z[:, 0]) - med) < 0.15
    assert abs(z[:, 2].mean() - gw @ gr) < 0.1
