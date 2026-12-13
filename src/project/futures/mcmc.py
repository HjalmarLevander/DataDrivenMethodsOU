"""Running-vol OU posterior for one fly-year, updated one close at a time.

Model   X_t - mu = phi (X_{t-1} - mu) + sd_d * r_{t-1}^beta * eps,  phi = exp(-kappa),
        r = EWMA(|dX|, hl 10) / EWMA(|dX|, hl 125), clipped to [0.2, 5].
Priors  the proposal's (Section 3, step 1) on z = (log h, log s, mu), h = log 2 / kappa the half-life in sessions:
        log h ~ U(log 1, log 2000),  log(s / s_dev) ~ N(0, 1.5^2),  mu ~ N(mu_dev, (5 s_dev)^2);  beta ~ N(0, 0.5^2) on GRID.
        (mu_dev, s_dev) = mean and sd of the earlier contract years (the anchor).
Data    six AR(1) sums per grid beta, weighted by r^(-2 beta): the contract year so far plus the earlier years scaled to
        PRIOR_N sessions, so each likelihood evaluation is O(1).
Sampler N chains of random-walk Metropolis in u = (log h, log sigma_d, mu) (a unit-Jacobian shear of z), proposal
        covariance 2.38^2/3 x the chains' covariance (every 25 steps), one proposal in five 3x wider; Gibbs on beta every
        5 steps.  The chains live through the contract year: the first draws() starts them around the MLE and burns in
        BURN steps; each later draws() runs STEPS_PER_OBS steps per new observation (MIN_STEPS..MAX_STEPS).
"""
import numpy as np
from scipy.optimize import minimize_scalar

LOG2, LOGH = np.log(2.0), (0.0, np.log(2000.0))
GRID, BETA_SD = np.round(np.arange(-0.5, 2.01, 0.1), 2), 0.5
A10, A125 = 0.5 ** (1 / 10), 0.5 ** (1 / 125)
BURN, STEPS_PER_OBS, MIN_STEPS, MAX_STEPS = 500, 20, 40, 600


def pair_terms(a, b):
    """The six sums contributed by the pairs (a, b) = (x_{t-1}, x_t): n, Sa, Sb, Saa, Sbb, Sab."""
    return np.stack([np.ones_like(a), a, b, a * a, b * b, a * b], -1)


def log_prior(z, mu_dev, s_dev, prior_sd=1.5, mu_scale=5.0):
    lh, ls, mu = z[..., 0], z[..., 1], z[..., 2]
    lp = -0.5 * ((ls - np.log(s_dev)) / prior_sd) ** 2 - 0.5 * ((mu - mu_dev) / (mu_scale * s_dev)) ** 2
    return np.where((lh >= LOGH[0]) & (lh <= LOGH[1]), lp, -np.inf)


def _profile(S, logh):
    """Conditional OU log-likelihood profiled over (mu, s) for each log h: (loglik, mu, s).  S = the six sums."""
    k = LOG2 / np.exp(np.asarray(logh, float))
    n, Sa, Sb, Saa, Sbb, Sab = S
    f = np.exp(-k)
    c, g = 1 - f * f, 1 - f
    A, B = n * g * g / c, g * (Sb - f * Sa) / c
    C, L = (Sbb - 2 * f * Sab + f * f * Saa) / c, n * np.log(c)
    mu = B / A
    s2 = np.maximum(C - B * mu, 1e-300) / n
    return -0.5 * (n * np.log(2 * np.pi * s2) + L + n), mu, np.sqrt(s2)


def joint_mle(S, n_grid=2001):
    """MLE of (log h, log s, mu) on the half-life support [1, 2000] sessions: a grid over log h, then refined."""
    g = np.linspace(*LOGH, n_grid)
    i = int(np.argmax(_profile(S, g)[0]))
    lo, hi = g[max(i - 1, 0)], g[min(i + 1, n_grid - 1)]
    r = minimize_scalar(lambda x: -float(_profile(S, x)[0]), bounds=(lo, hi), method="bounded", options={"xatol": 1e-10})
    lh = r.x if -r.fun >= _profile(S, g[i])[0] else g[i]
    _, mu, s = _profile(S, lh)
    return np.array([lh, np.log(float(s)), float(mu)])


def to_z(u):
    return np.stack([u[:, 0], u[:, 1] - 0.5 * np.log(-np.expm1(-2 * LOG2 / np.exp(u[:, 0]))), u[:, 2]], -1)


class VolRatio:
    """r_t from |dX| seen so far (pandas ewm(halflife).mean() with adjust=True, written as a running sum)."""

    def __init__(self):
        self.x, self.n10, self.n125 = None, np.zeros(2), np.zeros(2)

    def push(self, x):
        if self.x is not None:
            d = abs(x - self.x)
            self.n10 = self.n10 * A10 + (d, 1.0)
            self.n125 = self.n125 * A125 + (d, 1.0)
        self.x = x
        with np.errstate(all="ignore"):
            r = (self.n10[0] / self.n10[1]) / (self.n125[0] / self.n125[1]) if self.n10[1] else np.nan
        return float(np.clip(r, 0.2, 5)) if np.isfinite(r) else 1.0


def vsums(x):
    """Prior sums from an earlier contract year: weighted sums per grid beta (G, 6), pair count, sum of log r."""
    vr = VolRatio()
    r = np.array([vr.push(v) for v in x])[:-1]
    w = r[None] ** (-2 * GRID[:, None])
    return (w[..., None] * pair_terms(x[:-1], x[1:])[None]).sum(1), len(r), np.log(r).sum()


class VolMH:
    def __init__(self, anchor, W, N, L, n_chains=500):
        self.anchor, self.W, self.N, self.L, self.n = anchor, W, N, L, n_chains
        self.u, self.b, self.n_seen = None, None, 0.0

    def add(self, x0, x1, r0):
        """One new pair (x_{t-1}, x_t) with the vol ratio r_{t-1}."""
        self.W = self.W + (r0 ** (-2 * GRID))[:, None] * pair_terms(np.array([x0]), np.array([x1]))[0][None]
        self.N, self.L = self.N + 1, self.L + np.log(r0)

    def ll(self, u, j):
        k = LOG2 / np.exp(u[..., 0])
        s, mu = np.exp(u[..., 1] - 0.5 * np.log(-np.expm1(-2 * k))), u[..., 2]
        n, Sa, Sb, Saa, Sbb, Sab = np.moveaxis(self.W[j], -1, 0)
        f = np.exp(-k)
        v = s * s * (1 - f * f)
        w = mu * (1 - f)
        rr = Sbb - 2 * f * Sab + f * f * Saa - 2 * w * (Sb - f * Sa) + n * w * w
        return -0.5 * (self.N * np.log(2 * np.pi * v) + 2 * GRID[j] * self.L + rr / v) - 0.5 * (GRID[j] / BETA_SD) ** 2

    def move(self, steps, rng):
        mu_dev, s_dev = self.anchor
        C_ = self.n

        def post(u, j):
            """Log posterior; the likelihood is only evaluated inside the prior's support (half-life 1-2000 sessions)."""
            lp = log_prior(to_z(u), mu_dev, s_dev)
            ok = np.isfinite(lp)
            lp[ok] += self.ll(u[ok], j[ok])
            return lp

        if self.u is None:
            j0 = int(np.argmin(np.abs(GRID)))
            z = joint_mle(tuple(self.W[j0]))
            u0 = np.array([z[0], z[1] + 0.5 * np.log(-np.expm1(-2 * LOG2 / np.exp(z[0]))), z[2]])
            self.u = u0 + rng.uniform(-1, 1, (C_, 3)) * np.array([1.0, 0.1, 1.5 * float(np.exp(z[1]))])
            self.u[:, 0] = np.clip(self.u[:, 0], *LOGH)
            self.b = np.full(C_, j0)
        lp = post(self.u, self.b)
        for k in range(steps):
            if k % 25 == 0:
                C = np.linalg.cholesky(2.38 ** 2 / 3 * np.cov(self.u.T) + 1e-12 * np.eye(3))
            prop = self.u + np.where(rng.random(C_) < 0.2, 3.0, 1.0)[:, None] * rng.standard_normal((C_, 3)) @ C.T
            lq = post(prop, self.b)
            ok = np.log(rng.random(C_)) < lq - lp
            self.u[ok], lp[ok] = prop[ok], lq[ok]
            if len(GRID) > 1 and k % 5 == 4:
                L = self.ll(self.u[:, None, :], np.arange(len(GRID))[None])
                P = np.exp(L - L.max(1, keepdims=True))
                P /= P.sum(1, keepdims=True)
                self.b = (P.cumsum(1) < rng.random(C_)[:, None]).sum(1).clip(0, len(GRID) - 1)
                lp = post(self.u, self.b)

    def draws(self, rng):
        """(kappa, s, mu, beta) per chain, after the steps owed for the observations added since the last call."""
        new = self.N - self.n_seen
        self.move(BURN if self.u is None else int(np.clip(STEPS_PER_OBS * new, MIN_STEPS, MAX_STEPS)), rng)
        self.n_seen = self.N
        z = to_z(self.u)
        return LOG2 / np.exp(z[:, 0]), np.exp(z[:, 1]), z[:, 2], GRID[self.b]
