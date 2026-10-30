"""Bertram (2010) threshold mathematics, OU simulation and estimation.

OU spread: dX = -kappa (X - mu) dt + sigma dW, stationary sd s = sigma / sqrt(2 kappa).
Bertram's cycle: enter at mu - m, exit at mu + m, wait for the return to mu - m.
    E[T](m) = (2 pi / kappa) * erfi(m / (sqrt2 s))
    rate(m) = (2m - c) / E[T](m),   m* = argmax over m > c/2
m* depends on (kappa, sigma) only through s: kappa just rescales time.
"""
import numpy as np
from numba import njit
from scipy.optimize import brentq
from scipy.special import dawsn, erfi

LOG2 = np.log(2.0)
LOGH = np.linspace(0.0, np.log(2000.0), 61)  # half-life grid for the posterior, 1-2000 sessions


# ---------------------------------------------------------------- Bertram (2010)
def expected_cycle_time(m, kappa, s):
    return 2 * np.pi / kappa * erfi(np.asarray(m) / (np.sqrt(2) * s))


def rate(m, kappa, s, c):
    return (2 * np.asarray(m) - c) / expected_cycle_time(m, kappa, s)


def m_star_foc(s, c):
    """Root of the first-order condition m = c/2 + sqrt2 s F(m / (sqrt2 s)), F = Dawson."""
    def foc(m):
        return m - c / 2 - np.sqrt(2) * s * dawsn(m / (np.sqrt(2) * s))
    return brentq(foc, c / 2 + 1e-12, c / 2 + 20 * s, xtol=1e-14)


# In units u = m / (sqrt2 s) the objective depends on c / (sqrt2 s) only: tabulate once.
_U = np.linspace(1e-4, 6.0, 30_000)
_CHAT = np.exp(np.linspace(np.log(1e-3), np.log(10.0), 800))
_USTAR = np.array([_U[np.argmax(np.where(2 * _U > ch, (2 * _U - ch) / erfi(_U), -np.inf))]
                   for ch in _CHAT])


def m_star(s, c):
    """Optimal band, vectorised over s (used for posterior draws)."""
    s = np.asarray(s, float)
    chat = np.clip(c / (np.sqrt(2) * s), _CHAT[0], _CHAT[-1])
    return np.sqrt(2) * s * np.interp(np.log(chat), np.log(_CHAT), _USTAR)


# ---------------------------------------------------------------- simulation
def simulate_ou(n, kappa, s, rng, mu=0.0):
    """Daily path, exact discretisation, started from the stationary law."""
    phi = np.exp(-kappa)
    shocks = rng.normal(0, s * np.sqrt(1 - phi ** 2), n)
    x = np.empty(n)
    x[0] = rng.normal(0, s)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + shocks[t]
    return mu + x


@njit(cache=True)
def cycle_times(kappa, s, m, dt, n_cycles, seed):
    """Simulated times of full cycles -m -> +m -> -m, checking the barrier every dt."""
    np.random.seed(seed)
    phi = np.exp(-kappa * dt)
    sd = s * np.sqrt(1 - phi * phi)
    out = np.empty(n_cycles)
    x, t, target, k, legs = -m, 0.0, m, 0, 0
    while k < n_cycles:
        x = phi * x + sd * np.random.standard_normal()
        t += dt
        if (target > 0 and x >= target) or (target < 0 and x <= target):
            target = -target
            legs += 1
            if legs == 2:
                out[k] = t
                k, t, legs, x = k + 1, 0.0, 0, -m
    return out


# ---------------------------------------------------------------- estimation
def ou_mle(x):
    """Exact-transition MLE via the AR(1) regression x[t] = a + phi x[t-1] + e. Returns (kappa, s, mu)."""
    X = np.c_[np.ones(len(x) - 1), x[:-1]]
    (a, phi), *_ = np.linalg.lstsq(X, x[1:], rcond=None)
    phi = min(max(phi, 1e-6), 1 - 1e-6)
    resid = x[1:] - a - phi * x[:-1]
    return -np.log(phi), np.sqrt(resid.var() / (1 - phi ** 2)), a / (1 - phi)


@njit(cache=True)
def _kalman(x, kappa):
    """OU likelihood with the centre integrated out (flat prior), at unit daily volatility.
    State = (centre, stretch); returns sum v^2/S, sum log S, and the last centre mean and variance."""
    phi = np.exp(-kappa)
    s2 = 1.0 / (1.0 - phi * phi)
    mu, chi = x[0], 0.0
    a, b, c = s2, -s2, s2  # covariance of (centre, stretch) after the first observation
    q, logS = 0.0, 0.0
    for t in range(1, len(x)):
        chi = phi * chi
        b = phi * b
        c = phi * phi * c + s2 * (1 - phi * phi)
        S = a + 2 * b + c
        v = x[t] - mu - chi
        ka, kc = (a + b) / S, (b + c) / S
        mu, chi = mu + ka * v, chi + kc * v
        a, b, c = a - ka * ka * S, b - ka * kc * S, c - kc * kc * S
        q += v * v / S
        logS += np.log(S)
    return q, logS, mu, a


def posterior_draws(x, n, rng, s_dev=None):
    """Draws of (kappa, s, mu) from the proposal's joint posterior: log h ~ U(log 1, log 2000),
    log(s / s_dev) ~ N(0, 1.5^2), flat centre, exact OU likelihood.

    The density a Metropolis-Hastings sampler targets, computed by quadrature over the half-life
    (scale and centre integrate analytically), so there is no Monte Carlo error.
    """
    s_dev = np.std(x) if s_dev is None else s_dev
    n_obs = len(x) - 1
    kappa = LOG2 / np.exp(LOGH)
    q, logS, mu, var_mu = np.array([_kalman(x, k) for k in kappa]).T
    log_sd = 0.5 * np.log(q / n_obs)                     # daily volatility at its mode
    log_s = log_sd - 0.5 * np.log(-np.expm1(-2 * kappa))
    logp = -0.5 * n_obs * np.log(q / n_obs) - 0.5 * logS - 0.5 * ((log_s - np.log(s_dev)) / 1.5) ** 2
    w = np.exp(logp - logp.max())
    i = rng.choice(len(w), n, p=w / w.sum())
    step = LOGH[1] - LOGH[0]
    k = LOG2 / np.exp(np.clip(LOGH[i] + step * (rng.random(n) - 0.5), LOGH[0], LOGH[-1]))
    lsd = log_sd[i] + rng.standard_normal(n) / np.sqrt(2 * n_obs)
    s = np.exp(lsd - 0.5 * np.log(-np.expm1(-2 * k)))
    centre = mu[i] + np.sqrt(var_mu[i]) * np.exp(lsd) * rng.standard_normal(n)
    return k, s, centre


# ---------------------------------------------------------------- cycle-time variance and Sharpe
def cycle_time_moments(m, kappa, s, n_grid=4001):
    """Mean and variance of the full cycle time -m -> +m -> -m, by Siegert's recursion for OU first-passage
    moments: E[T^n](a->b) = n (2/sigma^2) int_a^b e^{V(y)} int_{-inf}^y e^{-V(z)} E[T^{n-1}](z->b) dz dy,
    V(x) = kappa x^2 / sigma^2. The two legs are independent mirror images, so the cycle is twice one leg."""
    sig2 = 2 * kappa * s * s
    lo = -m - 10 * s
    z = np.linspace(lo, m, n_grid)
    dz = z[1] - z[0]
    V = kappa * z * z / sig2

    def passage(prev):  # E[T^n](x -> m) on the grid, given E[T^(n-1)](x -> m)
        inner = np.concatenate([[0.0], np.cumsum(0.5 * (np.exp(-V[1:]) * prev[1:] + np.exp(-V[:-1]) * prev[:-1]) * dz)])
        f = np.exp(V) * inner * 2 / sig2
        outer = np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * dz)])
        return outer[-1] - outer                           # integral from x up to m

    t1 = passage(np.ones_like(z))
    t2 = 2 * passage(t1)
    i = np.argmin(np.abs(z + m))
    mean_leg, var_leg = t1[i], t2[i] - t1[i] ** 2
    return 2 * mean_leg, 2 * var_leg


def sharpe(m, kappa, s, c, rf=0.0):
    """Bertram's Sharpe ratio of the strategy: (mu - rf) / sigma per unit time, with
    mu = (2m - c) / E[T] and sigma^2 = (2m - c)^2 Var[T] / E[T]^3."""
    ET, VT = cycle_time_moments(m, kappa, s)
    mu = (2 * m - c) / ET
    return (mu - rf) / ((2 * m - c) * np.sqrt(VT / ET ** 3))


def m_star_sharpe(kappa, s, c, rf=0.0):
    grid = np.linspace(c / 2 + 1e-3 * s, 3 * s, 300)
    return grid[np.argmax([sharpe(m, kappa, s, c, rf) for m in grid])]


# ---------------------------------------------------------------- the report's step-by-step construction
def brownian(T, w0=0.0, dt=1e-2, rng=None):
    """Brownian motion on [0, T]: independent Gaussian increments dW ~ N(0, dt), accumulated."""
    rng = rng or np.random.default_rng()
    dW = rng.normal(0.0, np.sqrt(dt), int(T / dt))
    return w0 + np.concatenate([[0.0], np.cumsum(dW)])


def ou_from_brownian(W, alpha, nu, x0=0.0, dt=1e-2):
    """Euler steps of dX = -alpha X dt + nu dW, driven by a given Brownian path W."""
    x = np.empty(len(W))
    x[0] = x0
    for t in range(1, len(W)):
        x[t] = x[t - 1] - alpha * x[t - 1] * dt + nu * (W[t] - W[t - 1])
    return x
