import numpy as np

from ouspread.models import schwartz as sw


def simulate(rng, kappa=2.5, sigma=6.0, sig_e=0.3, mu_P=12.0, mu_Q=10.0, n_s=252, n_c=12):
    """One window of a 12-contract monthly curve under the model; contracts roll off and new ones list."""
    g = rng.normal(0, 2, 12); g -= g.mean(); dt = 1 / 252
    X = mu_P + rng.normal(0, sigma / np.sqrt(2 * kappa)); rows = []
    for j in range(n_s):
        if j:
            phi = np.exp(-kappa * dt); X = mu_P + phi * (X - mu_P) + rng.normal(0, sigma * np.sqrt((1 - phi ** 2) / (2 * kappa)))
        for c in range(n_c):
            tau = ((c + 1) * 21 - j % 21) / 252; mon = (j // 21 + c) % 12
            rows.append((j, tau, mon, g[mon] + mu_Q + np.exp(-kappa * tau) * (X - mu_Q) + rng.normal(0, sig_e)))
    s, tau, mon, y = map(np.array, zip(*rows))
    return sw.pack(y, tau, mon.astype(int), s.astype(int)), g


def explicit_loglik(theta, beta, data):
    """Plain scalar-state Kalman filter with beta plugged in."""
    y, tau, mon, start, dt = data; kappa, sigma, sig_e = sw.unpack(theta)
    g = np.r_[beta[2:], -beta[2:].sum()]; muP, muQ = beta[0], beta[1]
    a, P, ll = muP, sigma ** 2 / (2 * kappa), 0.0
    for j in range(len(start) - 1):
        if j:
            phi = np.exp(-kappa * dt[j]); a = muP + phi * (a - muP); P = phi ** 2 * P + sigma ** 2 * (1 - phi ** 2) / (2 * kappa)
        sl = slice(start[j], start[j + 1]); b = np.exp(-kappa * tau[sl])
        v = y[sl] - (g[mon[sl]] + muQ * (1 - b) + b * a); F = sig_e ** 2 * np.eye(len(b)) + P * np.outer(b, b)
        Fi = np.linalg.inv(F); ll += -0.5 * (np.linalg.slogdet(F)[1] + v @ Fi @ v + len(b) * np.log(2 * np.pi))
        Kg = P * b @ Fi; a += Kg @ v; P -= Kg @ b * P
    return ll


def test_integrated_likelihood_matches_explicit_filter():
    rng = np.random.default_rng(0); data, _ = simulate(rng, n_s=40)
    theta = np.array([np.log(70.0), np.log(5.0), np.log(0.4)]); beta = rng.normal(0, 1, sw.K)
    logdet, n, See, SEe, SEE = sw._suff(*sw.unpack(theta), *data)
    quad = -0.5 * (logdet + See - 2 * beta @ SEe + beta @ SEE @ beta + n * np.log(2 * np.pi))
    assert np.isclose(quad, explicit_loglik(theta, beta, data), rtol=1e-9)


def test_recovers_parameters_and_premium():
    rng = np.random.default_rng(1); data, g = simulate(rng)
    post = sw.fit(data, rng, n_chains=2, warmup=800, iters=1200, n_draws=500)
    hl = np.log(2) / post["kappa"] * 252
    assert 40 < np.median(hl) < 140                                       # true 70 sessions
    assert abs(np.median(post["sigma_e"]) - 0.3) < 0.03
    assert abs(np.median(post["mu_Q"]) - 10.0) < 1.0                     # the curve pins mu_Q tightly
    lo, hi = np.quantile(post["premium"], [0.01, 0.99]); assert lo < 2.0 < hi   # premium true 2; wide, but must cover
