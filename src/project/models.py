"""Bertram (2010), "Analytic solutions for optimal statistical arbitrage trading", and our extension.

The log price X follows an OU process, dX = -alpha X dt + eta dW (stationary sd s = eta / sqrt(2 alpha)). Bertram's strategy
enters at a, exits at m > a, and waits to return to a. Sections below follow the paper; equation numbers are his.
"""
import numpy as np
from numba import njit
from scipy.optimize import brentq
from scipy.special import dawsn, erfi

LOG2 = np.log(2.0)


# ====================================================================================================
# Simulating the OU process (the replication's ground truth)
# ====================================================================================================


def brownian(T, w0=0.0, dt=1e-2, rng=None):
    """Brownian motion on [0, T]: independent Gaussian increments dW ~ N(0, dt), accumulated."""
    rng = rng or np.random.default_rng()
    dW = rng.normal(0.0, np.sqrt(dt), int(T / dt))
    return w0 + np.concatenate([[0.0], np.cumsum(dW)])


def ou_from_brownian(W, alpha, eta, x0=0.0, dt=1e-2):
    """Euler steps of dX = -alpha X dt + eta dW (Bertram's notation), driven by a given Brownian path W."""
    x = np.empty(len(W))
    x[0] = x0
    for t in range(1, len(W)):
        x[t] = x[t - 1] - alpha * x[t - 1] * dt + eta * (W[t] - W[t - 1])
    return x


@njit(cache=True)
def _ou_euler_daily(n, alpha, eta, x0, dt, seed):
    """n daily values of the OU built as in brownian() + ou_from_brownian(): Wiener increments dW ~ N(0, dt), each followed
    by an Euler step X += -alpha X dt + eta dW. The increments are drawn on the fly (a stored path at dt = 1e-4 would not fit
    in memory)."""
    np.random.seed(seed)
    steps = round(1.0 / dt)
    keep, kick = 1.0 - alpha * dt, eta * np.sqrt(dt)
    x = np.empty(n)
    x[0] = x0
    for t in range(1, n):
        y = x[t - 1]
        for _ in range(steps):
            y = keep * y + kick * np.random.standard_normal()
        x[t] = y
    return x


def simulate_ou(n, kappa, s, rng, mu=0.0, dt=1e-4):
    """Daily path of length n, started from the long-run distribution N(0, s^2), built from Wiener increments (Euler, step dt)."""
    eta = s * np.sqrt(2 * kappa)
    return mu + _ou_euler_daily(n, kappa, eta, rng.normal(0, s), dt, int(rng.integers(2 ** 31)))


@njit(cache=True)
def trade_times(alpha, eta, a, m, dt, n_trades, seed):
    """Lengths of complete trades a -> m -> a: Wiener increments dW ~ N(0, dt), Euler steps X += -alpha X dt + eta dW,
    and the barriers checked after every step."""
    np.random.seed(seed)
    out = np.empty(n_trades)
    keep, kick = 1.0 - alpha * dt, eta * np.sqrt(dt)    # Euler step: X <- X - alpha X dt + eta dW = keep X + kick Z
    x, t, k, going_up = a, 0.0, 0, True
    while k < n_trades:
        x = keep * x + kick * np.random.standard_normal()
        t += dt
        if going_up and x >= m:
            going_up = False
        elif not going_up and x <= a:
            out[k] = t
            k, t, going_up, x = k + 1, 0.0, True, a
    return out


@njit(cache=True)
def strategy_pnl(alpha, eta, a, m, c, dt, n_days, seed):
    """Bertram's strategy on one simulated path: buy when X falls to a, sell when it rises to m, then wait flat for a again.
    Wiener increments and Euler steps of size dt; trades happen when a band is touched; cost c/2 at each fill.
    Returns the end-of-session price, the cumulative P&L marked to market, and the sessions of each buy and sell."""
    np.random.seed(seed)
    steps = round(1.0 / dt)
    keep, kick = 1.0 - alpha * dt, eta * np.sqrt(dt)
    x, holding, entry, realised = a, False, 0.0, 0.0
    price, pnl = np.empty(n_days), np.empty(n_days)
    buys, sells = np.full(n_days, -1), np.full(n_days, -1)
    nb = ns = 0
    for d in range(n_days):
        for _ in range(steps):
            x = keep * x + kick * np.random.standard_normal()
            if not holding and x <= a:
                holding, entry, realised = True, x, realised - c / 2
                if nb < n_days:
                    buys[nb] = d
                    nb += 1
            elif holding and x >= m:
                holding, realised = False, realised + (x - entry) - c / 2
                if ns < n_days:
                    sells[ns] = d
                    ns += 1
        price[d] = x
        pnl[d] = realised + (x - entry if holding else 0.0)
    return price, pnl, buys[:nb], sells[:ns]


def cycle_times(kappa, s, m, dt, n_cycles, seed):
    """The symmetric case of trade_times: trades -m -> +m -> -m, in units of the stationary sd s."""
    return trade_times(kappa, s * np.sqrt(2 * kappa), -m, m, dt, n_cycles, seed)


def many_trades(alpha, eta, a, m, dt, n_trades, seed, chunks=10):
    """trade_times split into independent chunks run in parallel on all cores (same distribution, more speed)."""
    from joblib import Parallel, delayed
    sizes = [n_trades // chunks + (i < n_trades % chunks) for i in range(chunks)]
    parts = Parallel(n_jobs=-1)(delayed(trade_times)(alpha, eta, a, m, dt, k, seed * 1000 + i) for i, k in enumerate(sizes))
    return np.concatenate(parts)


# ====================================================================================================
# Bertram (2010), section 2: trade length and return, in his notation (alpha, eta, a, m)
# ====================================================================================================


def bars(level, alpha, eta):
    """Bertram's rescaled level (section 2): level * sqrt(2 alpha) / eta."""
    return level * np.sqrt(2 * alpha) / eta


def trade_length_mean(a, m, alpha, eta):
    """Eq. (9): E[T] = pi (Erfi(mbar / sqrt2) - Erfi(abar / sqrt2)), divided by alpha to get real time."""
    abar, mbar = bars(a, alpha, eta), bars(m, alpha, eta)
    return np.pi * (erfi(mbar / np.sqrt(2)) - erfi(abar / np.sqrt(2))) / alpha


def _series(z, j):
    """Gamma(j/2) (sqrt2 z)^j / j! for an array of indices j (computed in logs to avoid overflow)."""
    from scipy.special import gammaln
    return np.exp(gammaln(j / 2) + j * np.log(np.sqrt(2) * abs(z)) - gammaln(j + 1)) * np.sign(z) ** j


def bertram_variance(abar, mbar, K=160):
    """Bertram's V[T] for the full trade a -> m -> a, in dimensionless time (divide by alpha^2 for real time):
        V = w1(mbar) - w1(abar) - w2(mbar) + w2(abar),  bars = level * sqrt(2 alpha) / eta,
    with Psi(x) = psi(x) - psi(1) as Bertram defines it (psi = digamma)."""
    from scipy.special import digamma
    k = np.arange(1, K + 1)
    j = 2 * np.arange(1, K // 2) - 1

    def w1(z):
        t = _series(z, k)
        return (0.5 * t.sum()) ** 2 - (0.5 * ((-1.0) ** k * t).sum()) ** 2

    def w2(z):
        return (_series(z, j) * (digamma(j / 2) - digamma(1.0))).sum()

    return w1(mbar) - w1(abar) - w2(mbar) + w2(abar)


def trade_length_var(a, m, alpha, eta):
    """V[T] = w1(mbar) - w1(abar) - w2(mbar) + w2(abar), divided by alpha^2 (Bertram eq. 10)."""
    return bertram_variance(bars(a, alpha, eta), bars(m, alpha, eta)) / alpha ** 2


def return_mean(a, m, c, alpha, eta):
    """Eq. (11): E[Return] per unit time. Each trade earns r = m - a - c and lasts E[T] on average."""
    return (m - a - c) / trade_length_mean(a, m, alpha, eta)


def return_var(a, m, c, alpha, eta):
    """Eq. (12): V[Return] per unit time, r^2 V[T] / E[T]^3."""
    return (m - a - c) ** 2 * trade_length_var(a, m, alpha, eta) / trade_length_mean(a, m, alpha, eta) ** 3


# ====================================================================================================
# Bertram (2010), section 3: optimal strategies
# ====================================================================================================


def optimal_entry(c, alpha, eta):
    """Eq. (13): the a < 0 solving e^(alpha a^2 / eta^2) (2a + c) = eta sqrt(pi / alpha) Erfi(a sqrt(alpha) / eta); exit m = -a."""
    from scipy.optimize import brentq
    k = np.sqrt(alpha) / eta
    return brentq(lambda a: np.exp((a * k) ** 2) * (2 * a + c) - eta * np.sqrt(np.pi / alpha) * erfi(a * k), -10 / k, -1e-12)


def optimal_entry_approx(c, alpha, eta):
    """Eq. (14): third-order Taylor approximation of eq. (13), valid for small a sqrt(alpha) / eta."""
    A = (c ** 3 * alpha ** 3 + 24 * c * alpha ** 2 * eta ** 2
         - 4 * np.sqrt(3 * c ** 4 * alpha ** 5 * eta ** 2 + 36 * c ** 2 * alpha ** 4 * eta ** 4) + 0j) ** (1 / 3)
    return (-c / 4 - c ** 2 * alpha / (4 * A) - A / (4 * alpha)).real


def sharpe(a, m, c, rf, alpha, eta):
    """Eq. (15): S = (mu - r*) / sigma with r* = rf / E[T], i.e. (m - a - c - rf) sqrt(E[T] / ((m - a - c)^2 V[T]))."""
    return (m - a - c - rf) * np.sqrt(trade_length_mean(a, m, alpha, eta) / ((m - a - c) ** 2 * trade_length_var(a, m, alpha, eta)))


def optimal_sharpe_entry(c, rf, alpha, eta):
    """Maximise eq. (16): the symmetric band a < 0, m = -a, with the highest Sharpe ratio."""
    from scipy.optimize import minimize_scalar
    s = eta / np.sqrt(2 * alpha)
    r = minimize_scalar(lambda a: -sharpe(a, -a, c, rf, alpha, eta), bounds=(-6 * s, -(c / 2) * 1.0001),
                        method="bounded", options={"xatol": 1e-12})
    return r.x


# ====================================================================================================
# The same results in units of the stationary sd s (symmetric band -m..+m); used by the checks and the extension
# ====================================================================================================


def expected_cycle_time(m, kappa, s):
    return 2 * np.pi / kappa * erfi(np.asarray(m) / (np.sqrt(2) * s))


def rate(m, kappa, s, c):
    return (2 * np.asarray(m) - c) / expected_cycle_time(m, kappa, s)


def m_star_foc(s, c):
    """Root of the first-order condition m = c/2 + sqrt2 s F(m / (sqrt2 s)), F = Dawson."""
    def foc(m):
        return m - c / 2 - np.sqrt(2) * s * dawsn(m / (np.sqrt(2) * s))
    return brentq(foc, c / 2 + 1e-12, c / 2 + 20 * s, xtol=1e-14)


# In units u = m / (sqrt2 s) the objective depends on c / (sqrt2 s) only, so the optimum is tabulated once.
_U = np.linspace(1e-4, 6.0, 30_000)
_CHAT = np.exp(np.linspace(np.log(1e-3), np.log(10.0), 800))
_USTAR = np.array([_U[np.argmax(np.where(2 * _U > ch, (2 * _U - ch) / erfi(_U), -np.inf))]
                   for ch in _CHAT])


def m_star(s, c):
    """Optimal band, vectorised over s (used for posterior draws)."""
    s = np.asarray(s, float)
    chat = np.clip(c / (np.sqrt(2) * s), _CHAT[0], _CHAT[-1])
    return np.sqrt(2) * s * np.interp(np.log(chat), np.log(_CHAT), _USTAR)


def bertram_signal(x, s, c, kappa=None, mu=0.0):
    """Bertram's rule applied to one observation: the band, where we sit, and what he would do.

    The single place the rule is stated. Backtests, the CLI and the posterior sweep call this
    rather than re-deriving the comparison, so there is one definition of "outside the band".

        x      the spread now, in spread units
        mu     the current centre; the rule acts on the deviation x - mu, not on x
        s      stationary sd of the spread
        c      round-trip cost, same units as x
        kappa  reversion speed. Optional, because m* does not depend on it -- kappa only
               rescales time -- so it is needed solely for the duration and rate figures.

    Enter long at -m*, reverse to short at +m*: a full cycle covers 2 m* and earns 2 m* - c.
    Inside the band the move you can expect does not cover the round trip, so do nothing.
    """
    s = float(s)
    m = float(m_star(s, c))
    d = float(x) - float(mu)
    out = {"m_star": m, "deviation": d, "z": d / s, "excess": abs(d) - m, "cycle_profit": 2 * m - c,
               "action": "LONG" if d <= -m else "SHORT" if d >= m else "FLAT"}
    if kappa:
        out.update(half_life=float(np.log(2) / kappa),
                   expected_cycle_time=float(expected_cycle_time(m, kappa, s)),
                   rate=float(rate(m, kappa, s, c)))
    return out


# ====================================================================================================
# Extension: estimating the parameters from data (MLE and the MCMC posterior)
# ====================================================================================================


LOGH = np.linspace(0.0, np.log(2000.0), 61)  # half-life grid for the posterior, 1-2000 sessions


def ou_mle(x):
    """Exact-transition MLE via the AR(1) regression x[t] = a + phi x[t-1] + e. Returns (kappa, s, mu)."""
    X = np.c_[np.ones(len(x) - 1), x[:-1]]
    (a, phi), *_ = np.linalg.lstsq(X, x[1:], rcond=None)
    phi = min(max(phi, 1e-6), 1 - 1e-6)
    resid = x[1:] - a - phi * x[:-1]
    return -np.log(phi), np.sqrt(resid.var() / (1 - phi ** 2)), a / (1 - phi)


@njit(cache=True)
def _ou_marginal_lik(x, kappa):
    """OU likelihood with the centre integrated out (flat prior), at unit daily volatility, computed recursively:
    each day updates the mean and variance of (centre, stretch) and scores the next observation by its prediction error.
    Returns sum v^2/S, sum log S, and the last centre mean and variance."""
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
    q, logS, mu, var_mu = np.array([_ou_marginal_lik(x, k) for k in kappa]).T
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
