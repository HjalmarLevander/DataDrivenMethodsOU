"""Running-vol OU posterior (moved from the research engine eng_vol.py, unchanged):
    X_t - mu = phi (X_{t-1} - mu) + sd_d * r_{t-1}^beta * eps,   r = EWMA(|dX|, hl 10) / EWMA(|dX|, hl 125), clipped to [0.2, 5]
beta ~ N(0, 0.5^2) on GRID, sampled jointly with (log h, log s, mu): MH on the three given beta, Gibbs on beta every 5
steps.  The six AR(1) sums are kept per grid beta, weighted by r^(-2 beta), so each likelihood is O(1)."""
import numpy as np

from ouspread.models.mcmc.metropolis import LOG2, LOGH, joint_mle, log_prior
from project.online import pair_terms

from .mcmc import BURN, MAX_STEPS, MIN_STEPS, N_CHAINS, STEPS_PER_OBS, SeqMH, to_z

GRID, BETA_SD = np.round(np.arange(-0.5, 2.01, 0.1), 2), 0.5
A10, A125 = 0.5 ** (1 / 10), 0.5 ** (1 / 125)


class VolRatio:
    """r_t from |dX| seen so far (pandas ewm(halflife).mean() with adjust=True, written as a running sum)."""

    def __init__(self):
        self.x, self.n10 = None, np.zeros(2)
        self.n125 = np.zeros(2)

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
    """Prior sums from an earlier contract year: weighted sums per grid beta (G, 6), pair count, sum log r."""
    vr = VolRatio()
    r = np.array([vr.push(v) for v in x])[:-1]
    w = r[None] ** (-2 * GRID[:, None])
    return (w[..., None] * pair_terms(x[:-1], x[1:])[None]).sum(1), len(r), np.log(r).sum()


class VolMH(SeqMH):
    def __init__(self, anchor, W, N, L):
        super().__init__(anchor)
        self.W, self.N, self.L, self.b = W, N, L, None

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
        mu_dev, s_dev = self.dev()

        def post(u, j):
            """Log posterior; the likelihood is only evaluated inside the prior's support (half-life 1-2000 sessions).
            Far outside it (kappa ~ 1e-17) exp(-kappa) rounds to 1 and the OU variance to 0."""
            lp = log_prior(to_z(u), mu_dev, s_dev)
            ok = np.isfinite(lp)
            lp[ok] += self.ll(u[ok], j[ok])
            return lp

        if self.u is None:
            j0 = int(np.argmin(np.abs(GRID)))
            z = joint_mle({"by_gap": {1: tuple(self.W[j0])}, "shift": 0.0, "w0": 1.0})
            u0 = np.array([z[0], z[1] + 0.5 * np.log(-np.expm1(-2 * LOG2 / np.exp(z[0]))), z[2]])
            self.u = u0 + rng.uniform(-1, 1, (N_CHAINS, 3)) * np.array([1.0, 0.1, 1.5 * float(np.exp(z[1]))])
            self.u[:, 0] = np.clip(self.u[:, 0], *LOGH)
            self.b = np.full(N_CHAINS, j0)
        lp = post(self.u, self.b)
        for k in range(steps):
            if k % 25 == 0:
                C = np.linalg.cholesky(2.38 ** 2 / 3 * np.cov(self.u.T) + 1e-12 * np.eye(3))
            prop = self.u + np.where(rng.random(N_CHAINS) < 0.2, 3.0, 1.0)[:, None] * rng.standard_normal((N_CHAINS, 3)) @ C.T
            lq = post(prop, self.b)
            ok = np.log(rng.random(N_CHAINS)) < lq - lp
            self.u[ok], lp[ok] = prop[ok], lq[ok]
            if len(GRID) > 1 and k % 5 == 4:
                L = self.ll(self.u[:, None, :], np.arange(len(GRID))[None])
                P = np.exp(L - L.max(1, keepdims=True))
                P /= P.sum(1, keepdims=True)
                self.b = (P.cumsum(1) < rng.random(N_CHAINS)[:, None]).sum(1).clip(0, len(GRID) - 1)
                lp = post(self.u, self.b)

    def draws(self, rng):
        """(kappa, s, mu, beta) per chain, after the steps owed for the observations added since the last call."""
        new = self.N - self.n_seen
        self.move(BURN if self.u is None else int(np.clip(STEPS_PER_OBS * new, MIN_STEPS, MAX_STEPS)), rng)
        self.n_seen = self.N
        z = to_z(self.u)
        return LOG2 / np.exp(z[:, 0]), np.exp(z[:, 1]), z[:, 2], GRID[self.b]
