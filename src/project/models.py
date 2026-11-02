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
    steps = int(round(1.0 / dt))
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
    return mu + _ou_euler_daily(n, kappa, eta, rng.normal(0, s), dt, int(rng.integers(2**31)))


@njit(cache=True)
def trade_times(alpha, eta, a, m, dt, n_trades, seed):
    """Lengths of complete trades a -> m -> a: Wiener increments dW ~ N(0, dt), Euler steps X += -alpha X dt + eta dW,
    and the barriers checked after every step."""
    np.random.seed(seed)
    out = np.empty(n_trades)
    keep, kick = (
        1.0 - alpha * dt,
        eta * np.sqrt(dt),
    )  # Euler step: X <- X - alpha X dt + eta dW = keep X + kick Z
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
    steps = int(round(1.0 / dt))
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
    parts = Parallel(n_jobs=-1)(
        delayed(trade_times)(alpha, eta, a, m, dt, k, seed * 1000 + i) for i, k in enumerate(sizes)
    )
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

    return (
        np.exp(gammaln(j / 2) + j * np.log(np.sqrt(2) * abs(z)) - gammaln(j + 1)) * np.sign(z) ** j
    )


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
    return bertram_variance(bars(a, alpha, eta), bars(m, alpha, eta)) / alpha**2


def return_mean(a, m, c, alpha, eta):
    """Eq. (11): E[Return] per unit time. Each trade earns r = m - a - c and lasts E[T] on average."""
    return (m - a - c) / trade_length_mean(a, m, alpha, eta)


def return_var(a, m, c, alpha, eta):
    """Eq. (12): V[Return] per unit time, r^2 V[T] / E[T]^3."""
    return (
        (m - a - c) ** 2
        * trade_length_var(a, m, alpha, eta)
        / trade_length_mean(a, m, alpha, eta) ** 3
    )


# ====================================================================================================
# Bertram (2010), section 3: optimal strategies
# ====================================================================================================


def optimal_entry(c, alpha, eta):
    """Eq. (13): the a < 0 solving e^(alpha a^2 / eta^2) (2a + c) = eta sqrt(pi / alpha) Erfi(a sqrt(alpha) / eta); exit m = -a."""
    from scipy.optimize import brentq

    k = np.sqrt(alpha) / eta
    return brentq(
        lambda a: np.exp((a * k) ** 2) * (2 * a + c) - eta * np.sqrt(np.pi / alpha) * erfi(a * k),
        -10 / k,
        -1e-12,
    )


def optimal_entry_approx(c, alpha, eta):
    """Eq. (14): third-order Taylor approximation of eq. (13), valid for small a sqrt(alpha) / eta."""
    A = (
        c**3 * alpha**3
        + 24 * c * alpha**2 * eta**2
        - 4 * np.sqrt(3 * c**4 * alpha**5 * eta**2 + 36 * c**2 * alpha**4 * eta**4)
        + 0j
    ) ** (1 / 3)
    return (-c / 4 - c**2 * alpha / (4 * A) - A / (4 * alpha)).real


def sharpe(a, m, c, rf, alpha, eta):
    """Eq. (15): S = (mu - r*) / sigma with r* = rf / E[T], i.e. (m - a - c - rf) sqrt(E[T] / ((m - a - c)^2 V[T]))."""
    return (m - a - c - rf) * np.sqrt(
        trade_length_mean(a, m, alpha, eta)
        / ((m - a - c) ** 2 * trade_length_var(a, m, alpha, eta))
    )


def optimal_sharpe_entry(c, rf, alpha, eta):
    """Maximise eq. (16): the symmetric band a < 0, m = -a, with the highest Sharpe ratio."""
    from scipy.optimize import minimize_scalar

    s = eta / np.sqrt(2 * alpha)
    r = minimize_scalar(
        lambda a: -sharpe(a, -a, c, rf, alpha, eta),
        bounds=(-6 * s, -(c / 2) * 1.0001),
        method="bounded",
        options={"xatol": 1e-12},
    )
    return r.x


# ====================================================================================================
# The same results in units of the stationary sd s (symmetric band -m..+m); used by the checks and the extension
# ====================================================================================================


def expected_cycle_time(m, kappa, s):
    return 2 * np.pi / kappa * erfi(np.asarray(m) / (np.sqrt(2) * s))


def rate(m, kappa, s, c):
    return (2 * np.asarray(m) - c) / expected_cycle_time(m, kappa, s)


def m_star_foc(s, c):
    """Reference root in dimensionless units; no lookup-domain clipping."""
    if not np.isfinite(s) or s <= 0 or not np.isfinite(c) or c < 0:
        raise ValueError("s must be positive and c nonnegative, both finite")
    if c == 0:
        return 0.0  # limiting optimum as the band shrinks
    chat = c / (np.sqrt(2.0) * s)
    u = brentq(lambda v: v - dawsn(v) - chat / 2, chat / 2, chat / 2 + 1, xtol=5e-15, rtol=1e-14)
    return max(float(np.sqrt(2.0) * s * u), np.nextafter(c / 2, np.inf))


# Retain the replication's interpolation inside its validated domain.
_U = np.linspace(1e-4, 6.0, 30_000)
_CHAT = np.exp(np.linspace(np.log(1e-3), np.log(10.0), 800))
_USTAR = np.array(
    [_U[np.argmax(np.where(2 * _U > ch, (2 * _U - ch) / erfi(_U), -np.inf))] for ch in _CHAT]
)


def m_star(s, c):
    """Optimal band; exact root outside the table and whenever feasibility is lost."""
    s = np.asarray(s, float)
    if np.any(~np.isfinite(s)) or np.any(s <= 0) or not np.isfinite(c) or c < 0:
        raise ValueError("s must be positive and c nonnegative, both finite")
    if c == 0:
        return np.zeros_like(s)
    flat = s.ravel()
    chat = c / (np.sqrt(2.0) * flat)
    out = np.sqrt(2.0) * flat * np.interp(np.log(chat), np.log(_CHAT), _USTAR)
    outside = (chat < _CHAT[0]) | (chat > _CHAT[-1]) | (out <= c / 2)
    for i in np.flatnonzero(outside):
        out[i] = m_star_foc(float(flat[i]), c)
    return out.reshape(s.shape)


# ====================================================================================================
# Extension: estimating the parameters from data (MLE and the MCMC posterior)
# ====================================================================================================


_APPROX_LOGH = np.linspace(
    0.0, np.log(2000.0), 61
)  # half-life grid for the posterior, 1-2000 sessions


def ou_mle(x):
    """Exact-transition MLE via the AR(1) regression x[t] = a + phi x[t-1] + e. Returns (kappa, s, mu)."""
    X = np.c_[np.ones(len(x) - 1), x[:-1]]
    (a, phi), *_ = np.linalg.lstsq(X, x[1:], rcond=None)
    phi = min(max(phi, 1e-6), 1 - 1e-6)
    resid = x[1:] - a - phi * x[:-1]
    return -np.log(phi), np.sqrt(resid.var() / (1 - phi**2)), a / (1 - phi)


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
    """Legacy grid/Gaussian approximation, retained for exploratory compatibility.

    This is not Metropolis-Hastings and is not the proposal's proper-prior model.
    The submission pipeline uses JointMH below.
    """
    s_dev = np.std(x) if s_dev is None else s_dev
    n_obs = len(x) - 1
    kappa = LOG2 / np.exp(_APPROX_LOGH)
    q, logS, mu, var_mu = np.array([_kalman(x, k) for k in kappa]).T
    log_sd = 0.5 * np.log(q / n_obs)  # daily volatility at its mode
    log_s = log_sd - 0.5 * np.log(-np.expm1(-2 * kappa))
    logp = (
        -0.5 * n_obs * np.log(q / n_obs) - 0.5 * logS - 0.5 * ((log_s - np.log(s_dev)) / 1.5) ** 2
    )
    w = np.exp(logp - logp.max())
    i = rng.choice(len(w), n, p=w / w.sum())
    step = _APPROX_LOGH[1] - _APPROX_LOGH[0]
    k = LOG2 / np.exp(
        np.clip(_APPROX_LOGH[i] + step * (rng.random(n) - 0.5), _APPROX_LOGH[0], _APPROX_LOGH[-1])
    )
    lsd = log_sd[i] + rng.standard_normal(n) / np.sqrt(2 * n_obs)
    s = np.exp(lsd - 0.5 * np.log(-np.expm1(-2 * k)))
    centre = mu[i] + np.sqrt(var_mu[i]) * np.exp(lsd) * rng.standard_normal(n)
    return k, s, centre


# Proposal inference: migrated from the independently tested research implementation.
from abc import ABC, abstractmethod
from dataclasses import dataclass
from scipy.stats import norm, rankdata

mean_round_trip_time = expected_cycle_time


@dataclass(frozen=True)
class Posterior:
    """Draws from p(kappa, s | data), and of the centre mu when the estimator estimates it.

    kappa, s : (n_draws,) float arrays, paired element-wise -- draw i is the
    joint pair (kappa[i], s[i]). Keeping them paired matters: kappa and s are
    correlated in the posterior and marginal summaries would lose that.
    mu : optional (n_draws,) centre draws, paired the same way. None means the
    estimator was handed a centred window and the centre is not its business.
    """

    kappa: np.ndarray
    s: np.ndarray
    mu: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.kappa.shape != self.s.shape:
            raise ValueError("kappa and s must have matching shapes")
        if self.kappa.ndim != 1:
            raise ValueError("kappa and s must be 1-D")
        if np.any(self.kappa <= 0) or np.any(self.s <= 0):
            raise ValueError("kappa and s must be strictly positive")
        if self.mu is not None and self.mu.shape != self.kappa.shape:
            raise ValueError("mu must match kappa and s")

    @property
    def n_draws(self) -> int:
        return self.kappa.size

    @property
    def is_degenerate(self) -> bool:
        """True for a point estimate dressed up as a posterior."""
        return self.n_draws == 1 or (np.ptp(self.kappa) == 0 and np.ptp(self.s) == 0)

    # -- pushforwards through the Bertram map -------------------------------
    def m_star_draws(self, c: float) -> np.ndarray:
        """p(m* | D): the induced distribution of the optimal entry threshold."""
        return m_star(self.s, c)

    def boundaries(self, c: float) -> tuple[np.ndarray, np.ndarray]:
        """Per-draw entry boundaries (lower, upper) = (mu - m*, mu + m*): buy at or below lower, sell at or above upper.
        These are what the proposal's p_buy and p_sell (eq. 4) count against."""
        if self.mu is None:
            raise ValueError("boundaries need centre draws; this posterior has none")
        m = self.m_star_draws(c)
        return self.mu - m, self.mu + m

    def rate_draws(self, m, c: float) -> np.ndarray:
        """p(rate | D) at a fixed band `m`. Depends on kappa, unlike m*."""
        return rate(m, self.kappa, self.s, c)

    def duration_draws(self, m) -> np.ndarray:
        """p(E[T] | D) at a fixed band `m`."""
        return mean_round_trip_time(m, self.kappa, self.s)

    def nsr(self, c: float) -> float:
        """Noise-to-signal ratio of the threshold, Std(m*) / Mean(m*).

        The proposal's gate. Zero by construction for a point estimator, which
        is exactly why a point estimator cannot implement this signal at all.
        """
        ms = self.m_star_draws(c)
        mu = float(np.mean(ms))
        return float("inf") if mu <= 0 else float(np.std(ms) / mu)

    def summary(self, c: float) -> dict:
        ms = self.m_star_draws(c)
        return {
            "n_draws": self.n_draws,
            "kappa_mean": float(np.mean(self.kappa)),
            "half_life_mean": float(np.mean(np.log(2.0) / self.kappa)),
            "s_mean": float(np.mean(self.s)),
            "m_star_mean": float(np.mean(ms)),
            "m_star_sd": float(np.std(ms)),
            "nsr": self.nsr(c),
        }


def point_posterior(kappa: float, s: float, mu: float | None = None) -> Posterior:
    """Wrap a point estimate so it satisfies the Posterior contract."""
    return Posterior(
        kappa=np.array([float(kappa)]),
        s=np.array([float(s)]),
        mu=None if mu is None else np.array([float(mu)]),
    )


class Estimator(ABC):
    """Base class for everything that turns a spread window into a Posterior.

    Contract
    --------
    `fit(y)` sees ONLY data the trader would have had at the decision date. The
    backtest engine enforces this by slicing, but do not reach outside `y` --
    no global means, no full-sample standardisation, no peeking at a test set.

    `fit` must be callable repeatedly on different windows and must not carry
    state between unrelated windows unless the estimator is explicitly
    sequential (see `SequentialEstimator`).

    Implementations should be deterministic given `rng`, so a run can be
    reproduced from a seed alone.
    """

    #: short identifier used in result tables and CLI flags; override it
    name: str = "unnamed"

    def __init__(self, n_draws: int = 1000, seed: int | None = None) -> None:
        self.n_draws = n_draws
        self.seed = seed

    @abstractmethod
    def fit(self, y: np.ndarray, rng: np.random.Generator) -> Posterior:
        """Return draws of (kappa, s) given the observed spread window `y`.

        `y` is assumed already centred (see rules/ for how the centre is
        estimated out of sample). Return a Posterior, never raw arrays.
        """

    def diagnostics(self) -> dict:
        """Optional: convergence stats, acceptance rates, ESS, timings.

        Reported alongside results. An estimator whose diagnostics say it did
        not converge should say so here rather than silently returning draws.
        """
        return {}

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r}, n_draws={self.n_draws})"


def gap_stats(y: np.ndarray, gaps: np.ndarray | None = None, w: np.ndarray | None = None) -> dict:
    """Sufficient statistics of the OU transition likelihood with an unknown centre, grouped by session gap.

    `gaps[i]` is the number of sessions between y[i-1] and y[i] (gaps[0] ignored). Returns {gap: (n, Sa, Sb, Saa, Sbb, Sab)}
    over pairs (a, b) = (y[i-1], y[i]) with that gap, so the likelihood costs O(number of distinct gaps), not O(n).
    Statistics are taken about y[0] to keep the sums well conditioned; `ou_loglik` undoes the shift.
    `w[i]` weights the transition into y[i] (w[0]: the first observation); weighted sums give sum_i w_i log p(y_i | y_i-1).
    """
    y = np.asarray(y, float)
    z = y - y[0]
    g = np.ones(len(y), int) if gaps is None else np.asarray(gaps, int)
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    out = {}
    for d in np.unique(g[1:]):
        k = np.flatnonzero(g[1:] == d) + 1
        a, b, v = z[k - 1], z[k], w[k]
        out[int(d)] = (v.sum(), v @ a, v @ b, v @ (a * a), v @ (b * b), v @ (a * b))
    return {"by_gap": out, "shift": float(y[0]), "w0": float(w[0])}


def ou_loglik(stats: dict, kappa, s, mu) -> np.ndarray:
    """Exact conditional log-likelihood of an OU with centre `mu` (proposal eq. 2), vectorised over parameter arrays:

    S_{u+D} | S_u ~ N( mu + e^{-kappa D} (S_u - mu),  s^2 (1 - e^{-2 kappa D}) )
    """
    kappa, s, m = (
        np.asarray(kappa, float),
        np.asarray(s, float),
        np.asarray(mu, float) - stats["shift"],
    )
    ll = 0.0
    for d, (n, Sa, Sb, Saa, Sbb, Sab) in stats["by_gap"].items():
        f = np.exp(-kappa * d)
        v = s * s * (1.0 - f * f)
        w = m * (1.0 - f)  # residual r = b - f a - w
        rr = Sbb - 2 * f * Sab + f * f * Saa - 2 * w * (Sb - f * Sa) + n * w * w
        ll = ll - 0.5 * (n * np.log(2.0 * np.pi * v) + rr / v)
    return ll


def decay_weights(n: int, halflife: float) -> np.ndarray:
    """Exponential observation weights, newest = 1.

    Used for the decayed / quasi-posterior (generalised Bayes) likelihood: it
    down-weights old transitions so the posterior tracks slow parameter drift.
    Note this makes the result a quasi-posterior, not a Bayes posterior -- its
    credible intervals are not automatically calibrated.
    """
    return 0.5 ** ((n - 1 - np.arange(n)) / halflife)


def _split(x):
    n = x.shape[1] // 2
    return np.vstack([x[:, :n], x[:, -n:]])


def _z(x):
    """Rank-normalise all draws jointly (Blom offsets)."""
    r = rankdata(x, method="average").reshape(x.shape)
    return norm.ppf((r - 0.375) / (x.size + 0.25))


def _rhat_raw(x):
    m, n = x.shape
    b, w = n * x.mean(1).var(ddof=1), x.var(1, ddof=1).mean()
    return float(np.sqrt(((n - 1) / n * w + b / n) / w)) if w > 0 else np.inf


def rhat(draws):
    """max(bulk, tail) rank-normalised split R-hat. Below 1.01 is the proposal's bar."""
    x = _split(np.asarray(draws, float))
    folded = np.abs(x - np.median(x))
    return max(_rhat_raw(_z(x)), _rhat_raw(_z(folded)))


def _ess_raw(x):
    """Multi-chain ESS with Geyer's initial monotone sequence (the Stan estimator)."""
    m, n = x.shape
    xc = x - x.mean(1, keepdims=True)
    f = np.fft.rfft(xc, 2 * n, axis=1)
    acov = np.fft.irfft(f * np.conj(f), axis=1)[:, :n] / n  # per-chain autocovariance
    w = x.var(1, ddof=1).mean()
    var_plus = (n - 1) / n * w + (n * x.mean(1).var(ddof=1) / n if m > 1 else 0.0)
    if var_plus <= 0:
        return float(m * n)
    rho = 1.0 - (w - acov.mean(0)) / var_plus
    rho[0] = 1.0
    pairs = rho[:-1:2] + rho[1::2]  # Geyer: sum adjacent pairs while positive
    k = np.argmax(pairs < 0) if (pairs < 0).any() else len(pairs)
    pairs = np.minimum.accumulate(pairs[:k])  # ... and keep them monotone
    tau = -1.0 + 2.0 * pairs.sum()
    return float(m * n / max(tau, 1.0 / np.log10(m * n)))


def ess_bulk(draws):
    return _ess_raw(_z(_split(np.asarray(draws, float))))


def ess_tail(draws):
    """min ESS of the 5% and 95% quantile indicators: how well the tails (where entry cut-offs live) are sampled."""
    x = _split(np.asarray(draws, float))
    q5, q95 = np.quantile(x, [0.05, 0.95])
    return min(_ess_raw((x <= q5).astype(float)), _ess_raw((x <= q95).astype(float)))


def summarise_chains(named: dict) -> dict:
    """{name: (chains, iterations)} -> {name: {rhat, ess_bulk, ess_tail}} plus the worst of each."""
    out = {
        k: {"rhat": rhat(v), "ess_bulk": ess_bulk(v), "ess_tail": ess_tail(v)}
        for k, v in named.items()
    }
    out["worst"] = {
        "rhat": max(d["rhat"] for d in out.values()),
        "ess_bulk": min(d["ess_bulk"] for d in out.values()),
        "ess_tail": min(d["ess_tail"] for d in out.values()),
    }
    return out


LOG2 = np.log(2.0)
LOGH = (0.0, np.log(2000.0))


def log_prior(z, mu_dev, s_dev, prior_sd=1.5, mu_scale=5.0):
    lh, ls, mu = z[..., 0], z[..., 1], z[..., 2]
    lp = (
        -0.5 * ((ls - np.log(s_dev)) / prior_sd) ** 2
        - 0.5 * ((mu - mu_dev) / (mu_scale * s_dev)) ** 2
    )
    return np.where((lh >= LOGH[0]) & (lh <= LOGH[1]), lp, -np.inf)


def log_post(z, stats, mu_dev, s_dev, prior_sd=1.5, mu_scale=5.0):
    lh, ls, mu = z[..., 0], z[..., 1], z[..., 2]
    lp = log_prior(z, mu_dev, s_dev, prior_sd, mu_scale)
    ok = np.isfinite(lp)
    ll = ou_loglik(stats, LOG2 / np.exp(np.where(ok, lh, 1.0)), np.exp(ls), mu)
    return np.where(ok, lp + ll, -np.inf)


def log_init(z, stats):
    """The first observation's stationary density N(y0; mu, s^2): adding it turns the conditional likelihood into the exact
    (unconditional) one. It keeps mu identified as kappa -> 0, which removes most of the slow-reversion overshoot
    (report/research_log/ERROR_ANALYSIS.md section 2)."""
    s, mu = np.exp(z[..., 1]), z[..., 2]
    return stats.get("w0", 1.0) * (
        -0.5 * np.log(2 * np.pi * s * s) - 0.5 * (stats["shift"] - mu) ** 2 / (s * s)
    )


def _profile(stats, logh, exact):
    """Profile log-likelihood over log h: for a given kappa the best mu and s have closed forms (weighted least squares),
    so the 3-D maximisation is 1-D. Returns (loglik, mu, s) on the array `logh`. Uses the grouped (weighted) statistics."""
    k = LOG2 / np.exp(np.asarray(logh, float))
    w0 = stats.get("w0", 1.0) if exact else 0.0
    A, B, C, L, W = (
        w0 + 0 * k,
        0 * k,
        0 * k,
        0 * k,
        w0 + 0 * k,
    )  # first observation is 0 in the shifted coordinates
    for d, (n, Sa, Sb, Saa, Sbb, Sab) in stats["by_gap"].items():
        f = np.exp(-k * d)
        c, g = 1 - f * f, 1 - f
        A, B = A + n * g * g / c, B + g * (Sb - f * Sa) / c
        C, L, W = C + (Sbb - 2 * f * Sab + f * f * Saa) / c, L + n * np.log(c), W + n
    mu = B / A
    s2 = np.maximum(C - B * mu, 1e-300) / W
    return -0.5 * (W * np.log(2 * np.pi * s2) + L + W), mu + stats["shift"], np.sqrt(s2)


def joint_mle(stats, y=None, exact=False, n_grid=2001):
    """Exact-transition MLE of (log h, log s, mu) on the half-life support [1, 2000] sessions: global and deterministic.
    The likelihood is profiled to one dimension (log h), searched on a fine grid, then refined between the grid neighbours.
    The earlier 3-D L-BFGS search was ill-posed on slow-reversion windows -- a flat ridge in (h, s, mu) -- and stopped
    wherever floating-point noise left it (DECISIONS 2026-10-21). exact=True adds the first observation's stationary density."""
    from scipy.optimize import minimize_scalar

    g = np.linspace(*LOGH, n_grid)
    i = int(np.argmax(_profile(stats, g, exact)[0]))
    lo, hi = g[max(i - 1, 0)], g[min(i + 1, n_grid - 1)]
    r = minimize_scalar(
        lambda x: -float(_profile(stats, x, exact)[0]),
        bounds=(lo, hi),
        method="bounded",
        options={"xatol": 1e-10},
    )
    lh = r.x if -r.fun >= _profile(stats, g[i], exact)[0] else g[i]
    _, mu, s = _profile(stats, lh, exact)
    return np.array([lh, np.log(float(s)), float(mu)])


class JointMH(Estimator):
    """The proposal's estimator. fit(y, rng, gaps=None) takes the RAW window (levels, not centred)."""

    name, joint = "mcmc", True

    def __init__(
        self,
        n_draws=1000,
        seed=None,
        mu_dev=None,
        s_dev=None,
        cost=None,
        n_chains=4,
        warmup=2000,
        iters=20000,
        likelihood="conditional",
        decay=None,
        prior_sd=1.5,
        mu_scale=5.0,
    ):
        self.prior_sd, self.mu_scale = prior_sd, mu_scale
        if prior_sd <= 0 or mu_scale <= 0:
            raise ValueError("Prior scales must be positive")
        super().__init__(n_draws=n_draws, seed=seed)
        self.decay = decay  # decay: half-life (sessions) of observation weights
        if likelihood not in ("conditional", "exact"):
            raise ValueError("likelihood must be 'conditional' (the submitted proposal) or 'exact'")
        self.exact = likelihood == "exact"
        self.mu_dev, self.s_dev, self.cost = mu_dev, s_dev, cost
        self.n_chains, self.warmup, self.iters, self._diag = n_chains, warmup, iters, {}

    def _run(self, stats, mu_dev, s_dev, z_mle, scale, rng, warmup, iters):
        """Random walk in u = (log h, log sigma_d, mu), sigma_d = s sqrt(1 - e^{-2 kappa}) the daily volatility.

        u -> z = (log h, log s, mu) is a shear (log s = log sigma_d - log sqrt(1 - e^{-2 kappa(h)})) with Jacobian exactly 1,
        so the target is the same posterior in z with the same priors, and proposals stay symmetric Gaussian -- but along
        u the data's tightest direction (sigma_d) is its own axis instead of a curved ridge, which is what let the plain
        z-walk under-sample the long half-life tail (tests/test_mcmc.py, exact case)."""
        C = self.n_chains
        to_z = lambda u: np.stack(
            [
                u[..., 0],
                u[..., 1] - 0.5 * np.log(-np.expm1(-2 * LOG2 / np.exp(u[..., 0]))),
                u[..., 2],
            ],
            -1,
        )
        u_mle = np.array(
            [z_mle[0], z_mle[1] + 0.5 * np.log(-np.expm1(-2 * LOG2 / np.exp(z_mle[0]))), z_mle[2]]
        )
        u = u_mle + rng.uniform(-1, 1, (C, 3)) * np.array(
            [1.0, 0.1, 1.5 * scale]
        )  # dispersed starts
        u[:, 0] = np.clip(u[:, 0], *LOGH)
        post = lambda v: (
            lambda z: (
                log_post(z, stats, mu_dev, s_dev, self.prior_sd, self.mu_scale)
                + (log_init(z, stats) if self.exact else 0.0)
            )
        )(to_z(v))
        lp = post(u)
        cov, lam = np.diag([0.3, 0.02, 0.3 * scale]) ** 2, 1.0
        L, keep, acc, hist = np.linalg.cholesky(cov), np.empty((C, iters, 3)), 0, []
        for it in range(warmup + iters):
            jump = np.where(rng.random(C) < 0.2, 3.0, 1.0)[
                :, None
            ]  # 1 in 5 proposals 3x wider (symmetric)
            prop = u + jump * np.sqrt(lam) * rng.standard_normal((C, 3)) @ L.T
            lq = post(prop)
            ok = np.log(rng.random(C)) < lq - lp
            u[ok], lp[ok] = prop[ok], lq[ok]
            if it < warmup:
                hist.append(u.copy())
                lam *= np.exp(
                    (ok.mean() - 0.23) / np.sqrt(it + 1)
                )  # Robbins-Monro scale toward 23%
                if it % 100 == 99 and it >= 199:  # covariance from pooled warm-up draws
                    h = np.concatenate(hist[len(hist) // 2 :])
                    cov = 2.38**2 / 3 * np.cov(h.T) + 1e-10 * np.eye(3)
                    L, lam = np.linalg.cholesky(cov), 1.0
            else:
                keep[:, it - warmup], acc = to_z(u), acc + ok.mean()
        return keep, acc / iters

    def fit(self, y, rng, gaps=None):
        y = np.asarray(y, float)
        stats = gap_stats(
            y, gaps, None if self.decay is None else decay_weights(len(y), self.decay)
        )
        mu_dev = y.mean() if self.mu_dev is None else self.mu_dev
        s_dev = y.std() if self.s_dev is None else self.s_dev
        z_mle = joint_mle(stats, y, self.exact)
        scale = float(np.exp(z_mle[1]))
        for attempt, mult in enumerate((1, 2)):
            keep, acc = self._run(
                stats, mu_dev, s_dev, z_mle, scale, rng, self.warmup, self.iters * mult
            )
            named = {"log_h": keep[..., 0], "log_s": keep[..., 1], "mu": keep[..., 2]}
            if self.cost is not None:
                m = m_star(np.exp(keep[..., 1]).ravel(), self.cost).reshape(keep.shape[:2])
                named |= {"m_star": m, "lower": keep[..., 2] - m, "upper": keep[..., 2] + m}
            d = summarise_chains(named)
            w = d["worst"]
            ok = w["rhat"] < 1.01 and w["ess_bulk"] > 400 and w["ess_tail"] > 400
            if ok:
                break
        self._diag = {
            "converged": bool(ok),
            "attempts": attempt + 1,
            "acceptance": float(acc),
            **{f"worst_{k}": v for k, v in w.items()},
            "per_quantity": d,
        }
        flat = keep.reshape(-1, 3)
        idx = np.linspace(0, len(flat) - 1, self.n_draws).astype(int)
        flat = flat[idx]
        return Posterior(kappa=LOG2 / np.exp(flat[:, 0]), s=np.exp(flat[:, 1]), mu=flat[:, 2])

    def diagnostics(self):
        return dict(self._diag)


class JointMLE(Estimator):
    """Exact-transition MLE of the joint model: the proposal's point-estimate baseline. Takes the RAW window."""

    name, joint = "mle_joint", True

    def __init__(self, n_draws=1, seed=None, likelihood="conditional", decay=None):
        super().__init__(n_draws=1, seed=seed)
        self.exact, self.decay = likelihood == "exact", decay

    def fit(self, y, rng, gaps=None):
        y = np.asarray(y, float)
        z = joint_mle(
            gap_stats(y, gaps, None if self.decay is None else decay_weights(len(y), self.decay)),
            y,
            self.exact,
        )
        return Posterior(
            kappa=np.array([LOG2 / np.exp(z[0])]), s=np.array([np.exp(z[1])]), mu=np.array([z[2]])
        )
