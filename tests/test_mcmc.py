"""The proposal's sampler, checked against things it does not share code with.

1. ou_loglik equals a naive sum of normal log-densities, including session gaps.
2. MH quantiles of half-life, s, mu and m* match an independent 3-D quadrature of the posterior on synthetic windows.
3. R-hat / ESS behave: ~1 and ~N on iid draws, R-hat >> 1 on chains stuck in different places.
"""
import numpy as np
import pytest
from scipy.stats import norm

from ouspread.core.bertram import m_star
from ouspread.core.ou import gap_stats, kappa_from_half_life, ou_loglik, simulate_ou
from ouspread.models.mcmc.diagnostics import ess_bulk, rhat
from ouspread.models.mcmc.metropolis import JointMH


def naive_loglik(y, gaps, kappa, s, mu):
    f = np.exp(-kappa * gaps[1:]); return norm.logpdf(y[1:], mu + f * (y[:-1] - mu), s * np.sqrt(1 - f * f)).sum()


def test_loglik_matches_naive_with_gaps():
    rng = np.random.default_rng(0); y = 15 + rng.normal(0, 2, 300).cumsum() * 0.2
    gaps = np.where(rng.random(300) < 0.05, 2, 1)
    for k, s, mu in ((0.03, 2.0, 15.0), (0.2, 0.7, 12.0), (0.001, 9.0, 30.0)):
        assert float(ou_loglik(gap_stats(y, gaps), k, s, mu)) == pytest.approx(naive_loglik(y, gaps, k, s, mu), rel=1e-9)


def quadrature(y, mu_dev, s_dev, c, n=64, n_mu=400, exact=False):
    """Posterior on a (log h, log s, mu) grid with the naive likelihood and the proposal's priors; weighted quantiles.
    mu spans the prior's +-6 sd: with long half-lives the data barely pin mu down and the prior sets its tails."""
    lh = np.linspace(0, np.log(2000), n); ls = np.log(y.std()) + np.linspace(-1.5, 3.0, n)
    mu = mu_dev + 5 * s_dev * np.linspace(-6, 6, n_mu)
    H, S, M = np.meshgrid(lh, ls, mu, indexing="ij"); k = np.log(2) / np.exp(H)
    f = np.exp(-k); v = np.exp(S) ** 2 * (1 - f * f); lp = np.zeros_like(H)
    for a, b in zip(y[:-1], y[1:]):
        lp += -0.5 * np.log(v) - 0.5 * (b - M - f * (a - M)) ** 2 / v
    lp += -0.5 * ((S - np.log(s_dev)) / 1.5) ** 2 - 0.5 * ((M - mu_dev) / (5 * s_dev)) ** 2
    if exact:                                                        # first observation from the stationary law
        lp += -S - 0.5 * (y[0] - M) ** 2 / np.exp(S) ** 2
    w = np.exp(lp - lp.max()).ravel(); w /= w.sum()
    vals = {"hl": np.exp(H).ravel(), "s": np.exp(S).ravel(), "mu": M.ravel(), "m*": m_star(np.exp(S).ravel(), c)}
    def q(x, p):
        o = np.argsort(x); cw = np.cumsum(w[o]); return x[o][np.searchsorted(cw, p)]
    return {k_: [q(x, p) for p in (0.05, 0.5, 0.95)] for k_, x in vals.items()}


@pytest.mark.parametrize("hl,seed,lik", [(5, 1, "conditional"), (20, 2, "conditional"), (60, 3, "conditional"), (20, 4, "exact"), (60, 5, "exact")])
def test_mh_matches_quadrature(hl, seed, lik):
    y = 20 + simulate_ou(252, kappa_from_half_life(hl), 3.0, np.random.default_rng(seed))
    mu_dev, s_dev, c = 20.0, 3.0, 0.05
    e = JointMH(n_draws=8000, mu_dev=mu_dev, s_dev=s_dev, cost=c, likelihood=lik); p = e.fit(y, np.random.default_rng(seed))
    ref = quadrature(y, mu_dev, s_dev, c, exact=lik == "exact")
    got = {"hl": np.log(2) / p.kappa, "s": p.s, "mu": p.mu, "m*": p.m_star_draws(c)}
    for name, (lo, med, hi) in ref.items():
        g = np.quantile(got[name], [0.05, 0.5, 0.95]); width = hi - lo
        assert abs(g[1] - med) < 0.08 * width, (name, g, (lo, med, hi))                  # median within 8% of the 90% width
        top = 0.35 if name in ("hl", "s", "m*") else 0.15   # the slow-reversion tail is long and thin: its 95% quantiles carry large MC error
        assert abs(g[0] - lo) < 0.15 * width and abs(g[2] - hi) < top * width, (name, g, (lo, med, hi))


def test_rhat_and_ess_behave():
    rng = np.random.default_rng(0); iid = rng.normal(size=(4, 2000))
    assert rhat(iid) < 1.01 and ess_bulk(iid) > 0.8 * iid.size
    stuck = iid + np.array([[0], [0], [3], [3]])
    assert rhat(stuck) > 1.5


def test_weighted_loglik_matches_naive_weighted_sum():
    """Decay weights: sum_i w_i log p(y_i | y_i-1), checked against a naive sum; ones change nothing; 2s double it."""
    from ouspread.core.ou import decay_weights
    rng = np.random.default_rng(1); y = 15 + rng.normal(0, 1, 260).cumsum() * 0.3
    gaps = np.where(rng.random(260) < 0.05, 2, 1); w = decay_weights(260, 40.0)
    for k, s, mu in ((0.03, 2.0, 15.0), (0.2, 0.7, 12.0)):
        f = np.exp(-k * gaps[1:]); naive = (w[1:] * norm.logpdf(y[1:], mu + f * (y[:-1] - mu), s * np.sqrt(1 - f * f))).sum()
        assert float(ou_loglik(gap_stats(y, gaps, w), k, s, mu)) == pytest.approx(naive, rel=1e-9)
        base = float(ou_loglik(gap_stats(y, gaps), k, s, mu))
        assert float(ou_loglik(gap_stats(y, gaps, np.ones(260)), k, s, mu)) == pytest.approx(base, rel=1e-12)
        assert float(ou_loglik(gap_stats(y, gaps, np.full(260, 2.0)), k, s, mu)) == pytest.approx(2 * base, rel=1e-12)


@pytest.mark.parametrize("exact", [False, True])
def test_profile_mle_is_global_and_stable(exact):
    """The profile MLE reaches at least the best of many brute-force L-BFGS starts, matches the full likelihood at its
    optimum, and is invariant to how the (identical) statistics are summed -- the old 3-D search was not."""
    from scipy.optimize import minimize
    from ouspread.models.mcmc.metropolis import LOGH, joint_mle, log_init
    for hl, seed in ((5, 1), (40, 2), (400, 3)):
        y = 20 + simulate_ou(252, kappa_from_half_life(hl), 3.0, np.random.default_rng(seed)); st = gap_stats(y)
        full = lambda z: float(ou_loglik(st, np.log(2) / np.exp(z[0]), np.exp(z[1]), z[2]) + (log_init(z, st) if exact else 0.0))
        z = joint_mle(st, y, exact)
        rng = np.random.default_rng(seed); best = -np.inf
        for _ in range(40):
            z0 = np.array([rng.uniform(*LOGH), np.log(y.std()) + rng.normal(0, 1), y.mean() + rng.normal(0, 3 * y.std())])
            with np.errstate(all="ignore"):                               # random starts probe s -> 0; harmless here
                r = minimize(lambda v: -full(v), z0, method="L-BFGS-B", bounds=[LOGH, (None, None), (None, None)])
            best = max(best, -r.fun) if np.isfinite(r.fun) else best
        assert full(z) >= best - 1e-6
        assert np.allclose(joint_mle(gap_stats(y, None, np.ones(len(y))), y, exact), z, rtol=1e-9, atol=1e-9)
