import numpy as np

from ouspread.models import centre as ce


P0 = 100.0


def model_cov(gap, kappa, Q, S2):
    """Joint prior covariance of the states (mu_0, chi_0, mu_1, chi_1, ...) for ONE contract, by direct construction."""
    T = len(gap); phi = np.exp(-kappa * gap); n = 2 * T; F = np.eye(n); out = np.zeros((n, n))
    m_cov = np.zeros((T, T)); c_cov = np.zeros((T, T))
    v_mu = np.cumsum(np.r_[P0, Q * gap[1:]])
    for i in range(T):
        for j in range(T):
            m_cov[i, j] = v_mu[min(i, j)]
            prod = np.prod(phi[min(i, j) + 1:max(i, j) + 1]) if i != j else 1.0
            c_cov[i, j] = S2 * prod
    for i in range(T):
        for j in range(T):
            out[2 * i, 2 * j], out[2 * i + 1, 2 * j + 1] = m_cov[i, j], c_cov[i, j]
    return out


def brute_smoother(x, gap, kappa, Q, S2, R):
    """Exact posterior of all states by Gaussian conditioning (no recursion): the check for the RTS code."""
    T = len(x); K = model_cov(gap, kappa, Q, S2); H = np.zeros((T, 2 * T))
    for t in range(T):
        H[t, 2 * t] = H[t, 2 * t + 1] = 1.0
    m0 = np.zeros(2 * T); m0[0::2] = x[0]
    G = K @ H.T @ np.linalg.inv(H @ K @ H.T + R * np.eye(T))
    return m0 + G @ (x - H @ m0), K - G @ H @ K


def simulate(rng, n, kappa=0.05, Q=0.004, S2=1.5, R=0.01):
    mu = x0 = 10.0; chi = rng.normal(0, np.sqrt(S2)); phi = np.exp(-kappa); x = []
    for _ in range(n):
        mu += rng.normal(0, np.sqrt(Q)); chi = phi * chi + rng.normal(0, np.sqrt(S2 * (1 - phi ** 2)))
        x.append(mu + chi + rng.normal(0, np.sqrt(R)))
    return np.array(x)


def test_filter_and_smoother_match_brute_force():
    rng = np.random.default_rng(0); gap = np.array([1, 1, 2, 1, 3, 1, 1, 2.0]); x = rng.normal(10, 2, len(gap)); kappa, Q, S2, R = 0.08, 0.05, 2.0, 0.3
    first = np.zeros(len(x), bool); first[0] = True
    mp, Pp, mf, Pf, _ = ce._filter(x, gap, first, kappa, Q, S2, R, P0)
    mean, cov = brute_smoother(x, gap, kappa, Q, S2, R)
    # filtered at the LAST row equals smoothed at the last row; run the EM-internal smoother through a one-step M-step instead:
    assert np.allclose(mf[-1], mean[-2:], atol=1e-6) and np.allclose([Pf[-1, 0], Pf[-1, 1], Pf[-1, 2]], [cov[-2, -2], cov[-2, -1], cov[-1, -1]], atol=1e-6)


def test_mstep_statistics_match_brute_force():
    rng = np.random.default_rng(1); gap = np.array([1, 1, 2, 1, 3, 1, 1, 2.0]); x = rng.normal(10, 2, len(gap)); kappa, Q, S2, R = 0.08, 0.05, 2.0, 0.3
    first = np.zeros(len(x), bool); first[0] = True
    q, s2, r, _ = ce._mstep(x, gap, first, kappa, Q, S2, R, P0)
    mean, cov = brute_smoother(x, gap, kappa, Q, S2, R); T = len(x); phi = np.exp(-kappa * gap)
    mu, ch = mean[0::2], mean[1::2]; sq = se = 0.0
    for t in range(T - 1):
        i, j = 2 * t, 2 * (t + 1)
        sq += ((mu[t + 1] - mu[t]) ** 2 + cov[j, j] + cov[i, i] - 2 * cov[j, i]) / gap[t + 1]
        se += ((ch[t + 1] - phi[t + 1] * ch[t]) ** 2 + cov[j + 1, j + 1] + phi[t + 1] ** 2 * cov[i + 1, i + 1] - 2 * phi[t + 1] * cov[j + 1, i + 1]) / (1 - phi[t + 1] ** 2)
    rr = sum((x[t] - mu[t] - ch[t]) ** 2 + cov[2 * t, 2 * t] + 2 * cov[2 * t, 2 * t + 1] + cov[2 * t + 1, 2 * t + 1] for t in range(T))
    assert np.isclose(q, sq / (T - 1)) and np.isclose(s2, (se + ch[0] ** 2 + cov[1, 1]) / T) and np.isclose(r, rr / T)


def test_em_is_monotone_and_recovers_noise_sizes():
    rng = np.random.default_rng(2); kappa, Q, S2, R = 0.05, 0.004, 1.5, 0.01
    x = simulate(rng, 6000, kappa, Q, S2, R); first = np.zeros(len(x), bool); first[0] = True; gap = np.ones(len(x))
    th, lls = (0.05, 0.5, 0.1), []
    for _ in range(40):
        *th, ll = ce._mstep(x, gap, first, kappa, *th, ce.P0); lls.append(ll)
    assert np.all(np.diff(lls) > -1e-6)
    fit = ce.em(x, gap, first, kappa, (0.05, 0.5, 0.1))
    assert 0.4 * Q < fit["Q"] < 2.5 * Q and 0.5 * S2 < fit["S2"] < 2 * S2                        # Q is weakly identified: loose band; tol 1e-6 would stop short of it
