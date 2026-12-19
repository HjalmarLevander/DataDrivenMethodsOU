"""The engine's posterior (futures/mcmc.py) recovers the parameters of a simulated OU; its MLE start and the two MLE
benchmarks (mle_ar1, mle_beta) match a brute-force maximum of the same likelihood."""
import numpy as np
import pytest

from project.futures.engine import mle_ar1, mle_beta
from project.futures.mcmc import GRID, LOG2, VolMH, VolRatio, _profile, joint_mle, pair_terms, vsums
from project.models import simulate_ou


@pytest.mark.parametrize("hl,seed", [(5, 1), (20, 2), (20, 7)])
def test_posterior_recovers_simulated_ou(hl, seed):
    """1,500 sessions of OU (half-life hl, s = 2, mu = 5), constant volatility: the 2-98% posterior interval of each
    parameter covers the truth, and the volatility exponent beta stays near 0."""
    rng = np.random.default_rng(seed)
    x = 5.0 + simulate_ou(1500, LOG2 / hl, 2.0, rng)
    k, s, mu, beta = VolMH((x.mean(), x.std()), *vsums(x), n_chains=300).draws(rng)
    for name, d, truth in (("half-life", LOG2 / k, hl), ("s", s, 2.0), ("mu", mu, 5.0)):
        lo, hi = np.quantile(d, [0.02, 0.98])
        assert lo < truth < hi, (name, lo, hi)
    assert abs(np.median(beta)) <= 0.3


def test_mle_start_is_the_likelihood_maximum():
    x = simulate_ou(600, LOG2 / 15, 1.0, np.random.default_rng(3))
    S = tuple(pair_terms(x[:-1], x[1:]).sum(0))
    z = joint_mle(S)
    g = np.linspace(0, np.log(2000), 200_001)
    assert abs(z[0] - g[np.argmax(_profile(S, g)[0])]) < 1e-3


def _vol_ou(n, beta, seed, phi=0.95, sd=0.3):
    """OU whose shock size is sd * r^beta, r the running vol ratio the engine computes from the path itself."""
    rng, vr, x = np.random.default_rng(seed), VolRatio(), np.zeros(n)
    r = vr.push(0.0)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + sd * r ** beta * rng.standard_normal()
        r = vr.push(x[t])
    return x


def test_mle_beta_is_the_brute_force_maximum():
    """mle_beta's closed form matches a direct weighted least-squares fit and Gaussian log-likelihood at every beta."""
    x = _vol_ou(1500, 1.0, 4)
    vr = VolRatio()
    r = np.array([vr.push(v) for v in x])[:-1]
    a, b = x[:-1], x[1:]
    best = []
    for beta in GRID:
        w = r ** (-2 * beta)
        A = np.c_[np.ones_like(a), a] * np.sqrt(w)[:, None]
        c, phi = np.linalg.lstsq(A, b * np.sqrt(w), rcond=None)[0]
        sd2 = np.mean(w * (b - c - phi * a) ** 2)
        var = sd2 * r ** (2 * beta)
        best.append(-0.5 * np.sum(np.log(2 * np.pi * var) + (b - c - phi * a) ** 2 / var))
    j = int(np.argmax(best))
    k, _, mu, beta = mle_beta(*vsums(x))
    assert beta == GRID[j]
    w = r ** (-2 * beta)
    A = np.c_[np.ones_like(a), a] * np.sqrt(w)[:, None]
    c, phi = np.linalg.lstsq(A, b * np.sqrt(w), rcond=None)[0]
    assert np.isclose(k, -np.log(phi)) and np.isclose(mu, c / (1 - phi))


@pytest.mark.parametrize("beta", [0.0, 1.0])
def test_mle_beta_recovers_beta(beta):
    """Shocks scaled by r^beta: the fitted beta is within 0.3 of the truth (0 is a plain OU)."""
    x = _vol_ou(3000, beta, 5)
    assert abs(mle_beta(*vsums(x))[3] - beta) <= 0.3


def test_mle_ar1_is_mle_beta_at_zero():
    x = simulate_ou(800, LOG2 / 10, 1.0, np.random.default_rng(6))
    W, N, _ = vsums(x)
    j0 = int(np.flatnonzero(GRID == 0)[0])
    k, _, mu = mle_ar1(W[j0], N)
    a, b = x[:-1], x[1:]
    c, phi = np.polyfit(a, b, 1)[::-1]
    assert np.isclose(k, -np.log(phi)) and np.isclose(mu, c / (1 - phi))


def test_mcmc_draws_match_the_exact_posterior():
    """The sampler draws from the posterior it defines: 4,000 chains after burn-in against the same posterior computed
    exactly on a grid over (log half-life, log sigma, mu) x every beta. Means agree within 4 Monte Carlo standard errors
    and standard deviations within 6%. The grid is centred on the MLE, not on the draws. mu has a heavy tail (at long
    half-lives the centre is barely identified), so its grid is wide: +-25 around the MLE, edge mass below 1e-8."""
    from scipy.special import logsumexp

    from project.futures.mcmc import log_prior, to_z
    rng = np.random.default_rng(5)
    x = 1.0 + simulate_ou(400, LOG2 / 8, 1.0, rng)
    W, N, L = vsums(x)
    post = VolMH((x.mean(), x.std()), W, N, L, n_chains=4000)
    *_, beta = post.draws(rng)
    u = post.u.copy()

    z = joint_mle(tuple(W[int(np.argmin(np.abs(GRID)))]))
    c1 = z[1] + 0.5 * np.log(-np.expm1(-2 * LOG2 / np.exp(z[0])))          # log sigma at the MLE
    shape = (120, 50, 300)
    axes = [np.linspace(0.0, np.log(2000.0), shape[0]), np.linspace(c1 - 0.5, c1 + 0.5, shape[1]),
            np.linspace(z[2] - 25, z[2] + 25, shape[2])]
    U = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    lp = log_prior(to_z(U), x.mean(), x.std())
    ok = np.isfinite(lp)
    ref, acc, lb = -np.inf, np.zeros(ok.sum()), []
    for j in range(len(GRID)):                      # sum over beta one value at a time (running log-sum-exp)
        lj = lp[ok] + post.ll(U[ok], np.full(ok.sum(), j))
        if lj.max() > ref:
            acc *= np.exp(ref - lj.max())
            ref = lj.max()
        acc += np.exp(lj - ref)
        lb.append(logsumexp(lj))
    pu = np.zeros(len(U))
    pu[ok] = acc / acc.sum()
    edge = pu.reshape(shape)
    assert edge[:, [0, -1], :].sum() < 1e-8 and edge[:, :, [0, -1]].sum() < 1e-8          # the grid holds the posterior
    for i in range(3):
        m = (pu * U[:, i]).sum()
        sd = np.sqrt((pu * (U[:, i] - m) ** 2).sum())
        assert abs(u[:, i].mean() - m) < 4 * sd / np.sqrt(len(u)), i
        assert abs(u[:, i].std() / sd - 1) < 0.06, i
    pb = np.exp(np.array(lb) - logsumexp(lb))
    m = (pb * GRID).sum()
    sd = np.sqrt((pb * (GRID - m) ** 2).sum())
    assert abs(beta.mean() - m) < 4 * sd / np.sqrt(len(beta))
    assert abs(beta.std() / sd - 1) < 0.06
