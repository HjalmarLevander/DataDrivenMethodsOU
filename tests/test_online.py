"""The online estimators and the moving-centre MCMC (src/project/online.py) against brute force."""
import numpy as np
from scipy.stats import multivariate_normal

from project.online import (LOG2, GridOU, OnlineOU, PathMCMC, _forward, _path, grid_posterior, pair_terms,
                            rhat, wquantile)


def dense(T, h, s, q, m0, tau2):
    """Mean and covariances of (mu, x) for x = mu + y, written out as dense matrices."""
    i = np.arange(T)
    phi = np.exp(-LOG2 / h)
    S_mu = tau2 + q * np.minimum.outer(i, i)
    S_y = s * s * phi ** np.abs(np.subtract.outer(i, i))
    return np.full(T, m0), S_mu, S_mu + S_y


def simulate(T, h, s, q, rng, m0=0.0):
    phi = np.exp(-LOG2 / h)
    mu = m0 + np.cumsum(np.r_[0, rng.normal(0, np.sqrt(q), T - 1)])
    y = np.empty(T)
    y[0] = rng.normal(0, s)
    for t in range(1, T):
        y[t] = phi * y[t - 1] + rng.normal(0, s * np.sqrt(1 - phi ** 2))
    return mu, mu + y


def test_forward_is_the_exact_gaussian_likelihood_and_filter():
    rng = np.random.default_rng(0)
    for h, s, q, m0, tau2 in [(5.0, 1.0, 0.01, 0.3, 4.0), (40.0, 2.5, 0.2, -1.0, 25.0), (300.0, 0.7, 1e-5, 2.0, 1.0)]:
        _, x = simulate(30, h, s, q, rng, m0)
        mean, S_mu, S_x = dense(30, h, s, q, m0, tau2)
        ll, m_last, v_last = _forward(x, h, s, q, m0, tau2)
        assert np.isclose(ll, multivariate_normal(mean, S_x).logpdf(x), atol=1e-8)
        K = S_mu @ np.linalg.inv(S_x)
        assert np.isclose(m_last, (mean + K @ (x - mean))[-1], atol=1e-8)
        assert np.isclose(v_last, (S_mu - K @ S_mu)[-1, -1], atol=1e-8)


def test_path_draws_have_the_exact_conditional_mean_and_variance():
    rng = np.random.default_rng(1)
    h, s, q, m0, tau2, T = 10.0, 1.0, 0.05, 0.0, 9.0, 25
    _, x = simulate(T, h, s, q, rng)
    mean, S_mu, S_x = dense(T, h, s, q, m0, tau2)
    K = S_mu @ np.linalg.inv(S_x)
    m, V = mean + K @ (x - mean), S_mu - K @ S_mu
    D = np.array([_path(x, h, s, q, m0, tau2, rng.standard_normal(T)) for _ in range(20000)])
    assert np.all(np.abs(D.mean(0) - m) < 5 * np.sqrt(np.diag(V) / 20000))
    assert np.allclose(D.var(0), np.diag(V), rtol=0.05)


def test_likelihood_differences_match_the_earlier_independent_kalman_code():
    """ouspread.models.moving_centre (written in October, Kalman filter, diffuse centre) and _forward (Cholesky of the path
    precision) are different algorithms for the same model; with a very wide prior on mu_0 their log-likelihoods differ by a
    constant only."""
    from ouspread.models.moving_centre import kf
    rng = np.random.default_rng(2)
    _, x = simulate(400, 20.0, 1.0, 0.01, rng)
    ours, old = [], []
    for h, sd, r in [(5, .3, .5), (20, .2, 1.0), (80, .1, 2.0), (300, .05, .25)]:
        kappa = LOG2 / h
        phi = np.exp(-kappa)
        s = sd / np.sqrt(1 - phi ** 2)
        q = r ** 2 * s ** 2 / 252                       # the old code's tau = r s / sqrt(252)
        Q, L, n = kf(x, np.ones(len(x)), kappa, r)[:3]
        old.append(-0.5 * (n * np.log(2 * np.pi * sd ** 2) + L + Q / sd ** 2))
        ours.append(_forward(x, h, s, q, 0.0, 1e10)[0])
    d = np.array(ours) - np.array(old)
    assert np.ptp(d) < 1e-3


def test_rolling_window_sums_are_exact():
    rng = np.random.default_rng(3)
    x = rng.standard_normal((2, 60)).cumsum(1) * 0.1 + rng.standard_normal((2, 60))
    est = OnlineOU(2)
    for t in range(1, 60):
        est.add(x[:, t - 1], x[:, t])
    for t in range(1, 20):
        est.drop(x[:, t - 1], x[:, t])
    assert np.allclose(est.S, pair_terms(x[:, 19:-1], x[:, 20:]).sum(1))


def test_grid_likelihood_integrates_the_centre_exactly():
    """GridOU's closed form against direct quadrature over mu of prod_t N(x_t; mu + phi (x_{t-1} - mu), v) N(mu; m0, tau^2)."""
    rng = np.random.default_rng(5)
    x = 3.0 + 0.5 * rng.standard_normal(40).cumsum() * 0.2 + rng.standard_normal(40)
    g = GridOU(1, np.array([4.0, 30.0]), np.array([0.3, 1.1]), lambda k, s: 0 * k, m0=2.0, tau=1.5)
    for t in range(1, 40):
        g.add(x[t - 1:t], x[t:t + 1])
    ll, _ = g.loglik()
    mu = np.linspace(-10, 14, 200001)
    for cell in range(4):
        phi, v = g.phi[cell], g.v[cell]
        r = x[1:, None] - mu - phi * (x[:-1, None] - mu)
        logf = (-0.5 * (r * r / v + np.log(2 * np.pi * v))).sum(0) - 0.5 * ((mu - 2.0) / 1.5) ** 2 - 0.5 * np.log(2 * np.pi * 1.5 ** 2)
        assert np.isclose(ll[0, cell], logf.max() + np.log(np.trapezoid(np.exp(logf - logf.max()), mu)), atol=1e-6)


def test_mcmc_matches_the_grid_posterior():
    rng = np.random.default_rng(4)
    _, x = simulate(400, 20.0, 1.0, 0.004, rng)
    sampler = PathMCMC(chains=16, rng=rng)
    th = sampler.run(x, iters=20000, warmup=2000, thin=10)
    G, w = grid_posterior(x, sampler.p, n=(96, 280, 120))
    for j in range(3):
        assert rhat(np.log(th[..., j])) < 1.03
        for qq in (.1, .5, .9):
            assert abs(np.log(np.quantile(th[..., j], qq)) - np.log(wquantile(G[:, j], w, qq))) < 0.15


def dense_v(T, h, s, qv, m0, tau2):
    """Mean and covariances of (mu, x) when the centre's innovation variance varies by day."""
    i = np.arange(T)
    phi = np.exp(-LOG2 / h)
    cum = np.concatenate([[0.0], np.cumsum(qv[1:])])
    S_mu = tau2 + np.minimum.outer(cum, cum)
    S_y = s * s * phi ** np.abs(np.subtract.outer(i, i))
    return np.full(T, m0), S_mu, S_mu + S_y


def test_forward_v_is_the_exact_likelihood_with_a_time_varying_centre_variance():
    from project.online import _forward_v
    rng = np.random.default_rng(10)
    for h, s, m0, tau2 in [(6.0, 1.0, 0.2, 4.0), (45.0, 2.0, -1.0, 16.0), (250.0, 0.6, 1.5, 2.0)]:
        T = 40
        qv = np.r_[0.0, np.exp(rng.normal(np.log(0.02), 0.8, T - 1))]          # a different variance every day
        mean, S_mu, S_x = dense_v(T, h, s, qv, m0, tau2)
        x = rng.multivariate_normal(mean, S_x)
        ll, m_last, v_last = _forward_v(x, h, s, qv, m0, tau2)
        assert np.isclose(ll, multivariate_normal(mean, S_x).logpdf(x), atol=1e-8)
        K = S_mu @ np.linalg.inv(S_x)
        assert np.isclose(m_last, (mean + K @ (x - mean))[-1], atol=1e-8)
        assert np.isclose(v_last, (S_mu - K @ S_mu)[-1, -1], atol=1e-8)


def test_forward_v_reduces_to_forward_when_the_variance_is_constant():
    from project.online import _forward, _forward_v
    rng = np.random.default_rng(11)
    _, x = simulate(120, 25.0, 1.0, 0.01, rng)
    for q in (1e-4, 0.01, 0.5):
        a = _forward(x, 25.0, 1.0, q, 0.0, 9.0)
        b = _forward_v(x, 25.0, 1.0, np.full(len(x), q), 0.0, 9.0)
        assert np.allclose(a, b, atol=1e-10)
