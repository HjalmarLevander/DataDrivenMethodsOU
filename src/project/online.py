"""Online posterior for an OU spread, updated one price at a time.

Daily OU = AR(1):  x_t = c + phi x_{t-1} + e,  e ~ N(0, sig^2),  phi = e^{-kappa}, mu = c / (1 - phi),
s = sig / sqrt(1 - phi^2). The likelihood depends on the data only through six sums over pairs (x_{t-1}, x_t),
so a price is added (or dropped from a rolling window) in O(1). With a conjugate Normal-Inverse-Gamma prior the
posterior is closed form: draws are exact and independent, no Markov chain and no burn-in.
Works on P paths at once (all arrays have a leading path axis).
"""
import numpy as np
from numba import njit, prange


def pair_terms(a, b):
    """The six sums contributed by the pairs (a, b) = (x_{t-1}, x_t): n, Sa, Sb, Saa, Sbb, Sab."""
    return np.stack([np.ones_like(a), a, b, a * a, b * b, a * b], -1)


class OnlineOU:
    def __init__(self, n_paths, lam=1e-6, a0=1e-3, b0=1e-3):
        self.S = np.zeros((n_paths, 6))
        self.lam, self.a0, self.b0 = lam, a0, b0          # weak prior: beta ~ N(0, sig^2 / lam), sig^2 ~ IG(a0, b0)

    def add(self, a, b):
        self.S += pair_terms(a, b)

    def drop(self, a, b):
        self.S -= pair_terms(a, b)

    def draws(self, n, rng):
        """n posterior draws per path of (kappa, s, mu); draws with phi outside (0, 1) (no reversion) are NaN."""
        n_, Sa, Sb, Saa, Sbb, Sab = self.S.T
        A11, A12, A22 = n_ + self.lam, Sa, Saa + self.lam                  # X'X + lam I, X = [1, x_{t-1}]
        det = A11 * A22 - A12 ** 2
        V = np.stack([A22, -A12, -A12, A11], -1).reshape(-1, 2, 2) / det[:, None, None]
        beta = np.einsum("pij,pj->pi", V, np.stack([Sb, Sab], -1))
        an = self.a0 + n_ / 2
        bn = self.b0 + 0.5 * (Sbb - beta[:, 0] * Sb - beta[:, 1] * Sab)
        sig2 = bn[:, None] / rng.gamma(an[:, None], 1.0, (len(an), n))
        L = np.linalg.cholesky(V)
        c, phi = (beta[:, None, :] + np.sqrt(sig2)[..., None] * (rng.standard_normal((len(an), n, 2)) @ L.transpose(0, 2, 1))).transpose(2, 0, 1)
        ok = (phi > 0) & (phi < 1)
        phi = np.where(ok, phi, np.nan)
        return -np.log(phi), np.sqrt(sig2 / (1 - phi ** 2)), c / (1 - phi)


class GridOU:
    """Same running sums, any prior on (kappa, sigma): the posterior on a (half-life, sigma) grid, with the centre mu
    integrated out exactly (given kappa, sigma it is Gaussian). sigma is the diffusion vol, dX = kappa (mu - X) dt + sigma dW.
    log_prior(kappa, sigma) is the log density; the grid is log-spaced, so each cell also carries kappa * sigma.
    mu ~ N(m0, tau^2)."""

    def __init__(self, n_paths, half_lives, sigmas, log_prior, m0=0.0, tau=100.0):
        h, sg = np.meshgrid(half_lives, sigmas, indexing="ij")
        self.kappa, self.sigma = (np.log(2) / h).ravel(), sg.ravel()
        self.phi = np.exp(-self.kappa)
        self.v = self.sigma ** 2 * -np.expm1(-2 * self.kappa) / (2 * self.kappa)     # one-day transition variance
        self.s = self.sigma / np.sqrt(2 * self.kappa)
        self.lp = log_prior(self.kappa, self.sigma) + np.log(self.kappa * self.sigma)
        self.S, self.x0, self.m0, self.tau = np.zeros((n_paths, 6)), None, m0, tau

    def add(self, a, b):
        if self.x0 is None:
            self.x0 = a.copy()                                   # sums are taken about the first price per path
        self.S += pair_terms(a - self.x0, b - self.x0)

    def drop(self, a, b):
        self.S -= pair_terms(a - self.x0, b - self.x0)

    def loglik(self):
        """log p(data | kappa, sigma) per (path, cell), mu integrated out, and the conditional mean of mu per cell."""
        n, Sa, Sb, Saa, Sbb, Sab = (q[:, None] for q in self.S.T)
        f, w, v = self.phi, 1 - self.phi, self.v
        A, B = Sbb - 2 * f * Sab + f * f * Saa, Sb - f * Sa
        m0 = self.m0 - self.x0[:, None]
        P = n * w * w / v + 1 / self.tau ** 2
        M = (w * B / v + m0 / self.tau ** 2) / P
        ll = -0.5 * n * np.log(2 * np.pi * v) - A / (2 * v) + 0.5 * M * M * P - 0.5 * m0 ** 2 / self.tau ** 2 - 0.5 * np.log(self.tau ** 2 * P)
        return ll, M + self.x0[:, None]

    def posterior(self):
        """Grid weights (paths, cells) and the conditional mean of mu in each cell."""
        ll, M = self.loglik()
        lw = ll + self.lp
        W = np.exp(lw - lw.max(1, keepdims=True))
        return W / W.sum(1, keepdims=True), M

    def draws(self, n, rng):
        """Joint draws of (kappa, s, mu) from the proposal's posterior (eq. 2 with its priors): sample a grid cell by its
        weight, then mu from its exact Gaussian conditional. This is what the Bertram threshold m*(theta, c) and the
        posterior gate (eq. 4) are mapped through."""
        nn, Sa, Sb, Saa, Sbb, Sab = (q[:, None] for q in self.S.T)
        f, w, v = self.phi, 1 - self.phi, self.v
        B = Sb - f * Sa
        m0 = self.m0 - self.x0[:, None]
        P = nn * w * w / v + 1 / self.tau ** 2                       # conditional precision of mu in each cell
        M = (w * B / v + m0 / self.tau ** 2) / P + self.x0[:, None]
        W, _ = self.posterior()
        out = []
        for i in range(W.shape[0]):
            cell = rng.choice(W.shape[1], n, p=W[i])
            mu = M[i, cell] + rng.standard_normal(n) / np.sqrt(P[i, cell])
            out.append((self.kappa[cell], self.s[cell], mu))
        return out

    def estimates(self):
        """Posterior medians of half-life, s and mu per path (mu: median over cells of its conditional mean; the mean
        would be dragged by near-unit-root cells, where mu is barely identified)."""
        W, M = self.posterior()
        def med(val):
            val = np.broadcast_to(val, W.shape)
            o = np.argsort(val, 1)
            cw = np.cumsum(np.take_along_axis(W, o, 1), 1)
            return np.take_along_axis(np.take_along_axis(val, o, 1), (cw < .5).sum(1, keepdims=True), 1)[:, 0]
        return med(np.log(2) / self.kappa), med(self.s), med(M)


LOG2, LOGH_MAX = np.log(2), np.log(2000)


@njit(cache=True, error_model="numpy")
def _forward(x, h, s, q, m0, tau2):
    """One pass over mu | x, theta for x_t = mu_t + y_t (y OU: half-life h, stationary sd s; mu_t = mu_{t-1} + N(0, q),
    mu_0 ~ N(m0, tau2)). The precision of the path is tridiagonal; this is its Cholesky factor, built and used on the fly.
    Returns log p(x | theta) with the whole path integrated out, and the mean and variance of mu on the LAST day."""
    T = x.shape[0]
    phi = np.exp(-LOG2 / h)
    v = s * s * (1 - phi * phi)
    o = -(1 / q + phi / v)                                     # off-diagonal of the precision
    ll = -0.5 * (x[0] ** 2 / s ** 2 + m0 ** 2 / tau2 + np.log(s * s) + np.log(tau2) + T * np.log(2 * np.pi))
    l_prev = z_prev = 0.0
    for t in range(T):
        if t == 0:
            d, b = 1 / s ** 2 + 1 / tau2, x[0] / s ** 2 + m0 / tau2
        else:
            r = x[t] - phi * x[t - 1]                          # OU residual on day t is r - mu_t + phi mu_{t-1}
            d, b = 1 / q + 1 / v, r / v
            ll -= 0.5 * (r * r / v + np.log(v) + np.log(q))
        if t < T - 1:
            r1 = x[t + 1] - phi * x[t]
            d += 1 / q + phi * phi / v
            b -= phi * r1 / v
        g = o / l_prev if t > 0 else 0.0
        l = np.sqrt(d - g * g)
        z = (b - g * z_prev) / l
        ll += 0.5 * z * z - np.log(l)
        l_prev, z_prev = l, z
    return ll, z_prev / l_prev, 1 / (l_prev * l_prev)


@njit(cache=True, error_model="numpy")
def _forward_many(x, h, s, q, m0, tau2):
    n = h.shape[0]
    ll, mean, var = np.empty(n), np.empty(n), np.empty(n)
    for i in range(n):
        ll[i], mean[i], var[i] = _forward(x, h[i], s[i], q[i], m0, tau2)
    return ll, mean, var


@njit(cache=True, parallel=True, error_model="numpy")
def _forward_grid(x, h, s, q, m0, tau2):
    n = h.shape[0]
    ll = np.empty(n)
    for i in prange(n):
        ll[i] = _forward(x, h[i], s[i], q[i], m0, tau2)[0]
    return ll


@njit(cache=True, error_model="numpy")
def _path(x, h, s, q, m0, tau2, eps):
    """One draw of the whole path mu | x, theta: the same factor, then back-substitution with noise eps."""
    T = x.shape[0]
    phi = np.exp(-LOG2 / h)
    v = s * s * (1 - phi * phi)
    o = -(1 / q + phi / v)
    l, g, z = np.empty(T), np.zeros(T), np.empty(T)
    for t in range(T):
        if t == 0:
            d, b = 1 / s ** 2 + 1 / tau2, x[0] / s ** 2 + m0 / tau2
        else:
            r = x[t] - phi * x[t - 1]
            d, b = 1 / q + 1 / v, r / v
        if t < T - 1:
            d += 1 / q + phi * phi / v
            b -= phi * (x[t + 1] - phi * x[t]) / v
        if t > 0:
            g[t] = o / l[t - 1]
        l[t] = np.sqrt(d - g[t] * g[t])
        z[t] = (b - (g[t] * z[t - 1] if t > 0 else 0.0)) / l[t]
    u = np.empty(T)
    u[T - 1] = (z[T - 1] + eps[T - 1]) / l[T - 1]
    for t in range(T - 2, -1, -1):
        u[t] = (z[t] + eps[t] - g[t + 1] * u[t + 1]) / l[t]
    return u


def to_theta(u, param="share"):
    """Sampler coordinates -> (half-life, s, q). sigma_d = s sqrt(1 - phi^2) is the OU's daily shock sd.
      "share":   (log h, log V, w) with V = sigma_d^2 + q the total daily shock variance (sharply identified) and
                 w = q / V in (0, 1) the share of each day's move that is permanent (moves the centre). w -> 1 is "a random walk".
      "sigma_d": (log h, log sigma_d, log q);  "s": (log h, log s, log q).
    At fixed h, log s and log sigma_d differ by a shift (Jacobian 1); "share" has Jacobian 1 / (2 w (1 - w)), see log_jac."""
    h = np.exp(u[..., 0])
    root = np.sqrt(-np.expm1(-2 * LOG2 / h))
    if param == "share":
        V, w = np.exp(u[..., 1]), u[..., 2]
        return np.stack([h, np.sqrt(V * (1 - w)) / root, V * w], -1)
    s = np.exp(u[..., 1]) / (root if param == "sigma_d" else 1.0)
    return np.stack([h, s, np.exp(u[..., 2])], -1)


def log_jac(u):
    """log |d(log sigma_d, log q) / d(log V, w)| = log 1 / (2 w (1 - w)), up to a constant."""
    return -np.log(u[..., 2] * (1 - u[..., 2]))


class PathMCMC:
    """MCMC with the centre as its own process:  x_t = mu_t + y_t,  y OU (half-life h, stationary sd s),
    mu_t = mu_{t-1} + N(0, q). Unknowns: the whole path mu_0..mu_{T-1} and theta = (h, s, q).
    Given theta the path is one Gaussian, so Metropolis runs on theta with the path integrated out exactly (`_forward`, O(T)),
    and paths or today's centre are drawn afterwards given each theta draw. (Updating mu one day at a time does not converge:
    q and the path are too tightly coupled.)
    Coordinates (log h, log V, w): V = sigma_d^2 + q is the total daily shock variance, which the data pin down, and w = q / V
    is the share of each day's move that is permanent. The posterior has a sheet at w -> 1 ("it is a random walk": the OU part
    vanishes and h is unidentified); in (log sigma_d, log q) that sheet is an endless funnel that random-walk steps cannot
    cross, in w it is a bounded strip. Random-walk Metropolis whose shape is learned from the pooled chains during the first
    warmup (adaptive Metropolis, size tuned to ~25% acceptance), then frozen. Later calls warm-start from the last state.
    Checked against the exact grid posterior (grid_posterior) and by simulation-based calibration.
    Priors: log h ~ U(0, log 2000); log s ~ N(ls0, 1.5^2); log q ~ N(lq0, 2^2); mu_0 ~ N(m0, tau^2), truncated to 5 prior sds.
    prior=None takes them from the window (ls0 = log sd, lq0 = log (0.05 sd)^2, m0 = mean, tau = 5 sd): past data only, but
    data-dependent; pass a dict to fix them."""

    def __init__(self, chains=16, prior=None, rng=None):
        self.C, self.prior, self.rng, self.u = chains, prior, rng or np.random.default_rng(), None

    def hyper(self, x):
        sd = x.std()
        p = dict(m0=x.mean(), tau=5 * sd, ls0=np.log(sd), lq0=np.log((0.05 * sd) ** 2))
        return {**p, **(self.prior or {})}

    def logpost(self, u, x, p):
        """Log posterior density in (log h, log V, w); -inf outside the support or the 5-sd box (at q ~ 1e-200 the Cholesky
        would subtract numbers of size 1/q^2)."""
        inside = (u[:, 2] > 0) & (u[:, 2] < 1)
        uu = np.where(inside[:, None], u, 0.5)
        th = to_theta(uu)
        ls, lq = np.log(th[:, 1]), np.log(th[:, 2])
        ok = inside & (u[:, 0] >= 0) & (u[:, 0] <= LOGH_MAX) & (np.abs(ls - p["ls0"]) <= 7.5) & (np.abs(lq - p["lq0"]) <= 10)
        th = np.where(ok[:, None], th, 1.0)
        ll = _forward_many(x, th[:, 0], th[:, 1], th[:, 2], p["m0"], p["tau"] ** 2)[0]
        out = ll - 0.5 * ((ls - p["ls0"]) / 1.5) ** 2 - 0.5 * ((lq - p["lq0"]) / 2) ** 2 + log_jac(uu)
        return np.where(ok & np.isfinite(out), out, -np.inf)

    def run(self, x, iters=5000, warmup=2000, thin=5):
        """Returns theta draws (draws, chains, 3) = (half-life, s, q)."""
        x, C, rng = np.asarray(x, float), self.C, self.rng
        self.p = p = self.hyper(x)
        adapt = self.u is None
        if adapt:
            start = lambda n: np.column_stack([rng.uniform(np.log(2), np.log(500), n), np.log(np.diff(x).var()) + rng.normal(0, .1, n),
                                               rng.uniform(.02, .6, n)])
            self.u = start(C)
            for _ in range(100):                       # redraw any start outside the support
                bad = ~np.isfinite(self.logpost(self.u, x, p))
                if not bad.any():
                    break
                self.u[bad] = start(bad.sum())
            self.L, self.lam = np.diag([.3, .05, .05]), 1.0
        lp, hist, keep, acc = self.logpost(self.u, x, p), [], [], 0.0
        for i in range(warmup + iters):
            prop = self.u + np.sqrt(self.lam) * rng.standard_normal((C, 3)) @ self.L.T
            lq = self.logpost(prop, x, p)
            ok = np.log(rng.random(C)) < lq - lp
            self.u[ok], lp[ok] = prop[ok], lq[ok]
            acc += ok.mean()
            if i < warmup:
                hist.append(self.u.copy())
                if (i + 1) % 100 == 0:
                    self.lam *= np.exp(acc / 100 - .25)
                    acc = 0.0
                    if adapt and 300 <= i + 1 <= warmup // 2 + 300:
                        H = np.concatenate(hist[len(hist) // 2:])
                        self.L, self.lam = np.linalg.cholesky(np.cov(H.T) * 2.38 ** 2 / 3 + 1e-10 * np.eye(3)), 1.0
            elif (i - warmup) % thin == 0:
                keep.append(to_theta(self.u))
        return np.array(keep)

    def centre(self, x, th):
        """Mean and variance of today's centre (the last day of x) given each theta draw th (n, 3): past data only."""
        return _forward_many(np.asarray(x, float), th[:, 0], th[:, 1], th[:, 2], self.p["m0"], self.p["tau"] ** 2)[1:]

    def paths(self, x, th):
        """One path draw per theta draw (n, 3) -> (n, T): uses the whole window (a smoother, not a trading signal)."""
        x = np.asarray(x, float)
        return np.array([_path(x, h, s, q, self.p["m0"], self.p["tau"] ** 2, self.rng.standard_normal(len(x))) for h, s, q in th])


def grid_posterior(x, p, n=(96, 280, 120)):
    """The same posterior on a (log h, log sigma_d, log q) grid: exact up to the grid, no Markov chain. For checking the MCMC.
    The sigma_d axis must reach far down (here e^-6 x the sd of daily changes): the "random walk" sheet, where the OU part
    vanishes, holds much of the long half-life tail, and cutting it off understates that tail."""
    x = np.asarray(x, float)
    sd = np.diff(x).std()
    axes = [np.linspace(0, LOGH_MAX, n[0]), np.log(sd) + np.linspace(-6, 0.5, n[1]), p["lq0"] + np.linspace(-9, 6, n[2])]
    U = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    h, s, q = to_theta(U, "sigma_d").T
    lw = _forward_grid(x, h, s, q, p["m0"], p["tau"] ** 2)
    lw += -0.5 * ((np.log(s) - p["ls0"]) / 1.5) ** 2 - 0.5 * ((U[:, 2] - p["lq0"]) / 2) ** 2
    w = np.exp(lw - lw.max())
    return to_theta(U, "sigma_d"), w / w.sum()


def wquantile(v, w, qs):
    o = np.argsort(v)
    return np.interp(qs, np.cumsum(w[o]) - w[o] / 2, v[o])


def ess(draws):
    """Bulk effective sample size of a (draws, chains) array (variogram estimator with Geyer's initial positive sequence)."""
    n, m = draws.shape
    W = draws.var(0, ddof=1).mean()
    var = (n - 1) / n * W + draws.mean(0).var(ddof=1)
    rho = [1.0]
    for t in range(1, n):
        rho.append(1 - ((draws[t:] - draws[:-t]) ** 2).mean() / (2 * var))
        if t % 2 == 0 and rho[-1] + rho[-2] < 0:
            rho = rho[:-2]
            break
    return n * m / (-1 + 2 * np.sum(rho))


def rhat(draws):
    """Split R-hat of a (draws, chains) array."""
    n = draws.shape[0] // 2
    z = np.concatenate([draws[:n], draws[n:2 * n]], 1)
    w, b = z.var(0, ddof=1).mean(), n * z.mean(0).var(ddof=1)
    return np.sqrt(((n - 1) / n * w + b / n) / w)


@njit(cache=True, error_model="numpy")
def _forward_v(x, h, s, qv, m0, tau2):
    """`_forward` with a DAY-SPECIFIC centre-innovation variance: mu_t = mu_{t-1} + N(0, qv[t]), qv[0] unused.
    The path's precision is still tridiagonal, so the exact O(T) integral is unchanged -- only the entries differ.
    Returns log p(x | theta) with the path integrated out, and the mean and variance of mu on the last day."""
    T = x.shape[0]
    phi = np.exp(-LOG2 / h)
    v = s * s * (1 - phi * phi)
    ll = -0.5 * (x[0] ** 2 / s ** 2 + m0 ** 2 / tau2 + np.log(s * s) + np.log(tau2) + T * np.log(2 * np.pi))
    l_prev = z_prev = 0.0
    for t in range(T):
        if t == 0:
            d, b = 1 / s ** 2 + 1 / tau2, x[0] / s ** 2 + m0 / tau2
        else:
            r = x[t] - phi * x[t - 1]
            d, b = 1 / qv[t] + 1 / v, r / v
            ll -= 0.5 * (r * r / v + np.log(v) + np.log(qv[t]))
        if t < T - 1:
            d += 1 / qv[t + 1] + phi * phi / v
            b -= phi * (x[t + 1] - phi * x[t]) / v
        g = (-(1 / qv[t] + phi / v)) / l_prev if t > 0 else 0.0     # off-diagonal linking t-1 and t
        l = np.sqrt(d - g * g)
        z = (b - g * z_prev) / l
        ll += 0.5 * z * z - np.log(l)
        l_prev, z_prev = l, z
    return ll, z_prev / l_prev, 1 / (l_prev * l_prev)


@njit(cache=True, error_model="numpy")
def _forward_v_many(x, h, s, q0, gamma, z, m0, tau2):
    """`_forward_v` over parameter arrays, with log qv[t] = log q0 + gamma z[t] built inside."""
    n = h.shape[0]
    T = x.shape[0]
    ll, mean, var = np.empty(n), np.empty(n), np.empty(n)
    qv = np.empty(T)
    for i in range(n):
        for t in range(T):
            qv[t] = q0[i] * np.exp(gamma[i] * z[t])
        ll[i], mean[i], var[i] = _forward_v(x, h[i], s[i], qv, m0, tau2)
    return ll, mean, var


class CovPathMCMC(PathMCMC):
    """The moving-centre model with an OBSERVABLE driving how much of each day's move is permanent:

        x_t = mu_t + y_t,   y OU(half-life h, stationary sd s),   mu_t = mu_{t-1} + N(0, q_t),
        log q_t = log q0 + gamma z_t

    z is a standardised, causal covariate known at time t -- standardised log dollar volume, for instance. gamma > 0 says
    that heavy-volume days move the centre for good, which is the Engelberg-Gao-Jagannathan mechanism written into the model
    instead of imposed as a veto: on such a day the filtered centre moves toward the price, so the deviation the rule sees
    shrinks and it declines to trade of its own accord.

    Sampled in (log h, log V, w, gamma) with V = sigma_d^2 + q0 and w = q0 / V the BASELINE permanent share (at z = 0, so no
    longer the average share once gamma is non-zero). Priors as PathMCMC, plus gamma ~ N(0, gamma_sd^2).
    The path is integrated out exactly by `_forward_v`, so nothing about the inference is approximate."""

    def __init__(self, chains=16, prior=None, rng=None, gamma_sd=1.0):
        super().__init__(chains=chains, prior=prior, rng=rng)
        self.gamma_sd = gamma_sd

    def logpost(self, u, x, p):
        inside = (u[:, 2] > 0) & (u[:, 2] < 1)
        uu = np.where(inside[:, None], u, 0.5)
        th = to_theta(uu[:, :3])
        ls, lq = np.log(th[:, 1]), np.log(th[:, 2])
        gam = u[:, 3]
        ok = (inside & (u[:, 0] >= 0) & (u[:, 0] <= LOGH_MAX) & (np.abs(ls - p["ls0"]) <= 7.5)
              & (np.abs(lq - p["lq0"]) <= 10) & (np.abs(gam) <= 5 * self.gamma_sd))
        th = np.where(ok[:, None], th, 1.0)
        ll = _forward_v_many(x, th[:, 0], th[:, 1], th[:, 2], np.where(ok, gam, 0.0), self.z,
                             p["m0"], p["tau"] ** 2)[0]
        out = (ll - 0.5 * ((ls - p["ls0"]) / 1.5) ** 2 - 0.5 * ((lq - p["lq0"]) / 2) ** 2
               - 0.5 * (gam / self.gamma_sd) ** 2 + log_jac(uu))
        return np.where(ok & np.isfinite(out), out, -np.inf)

    def centre_v(self, x, z, th):
        """Mean and variance of TODAY's centre (the last day of x) given each draw th (n, 4) = (h, s, q0, gamma)."""
        x, z = np.asarray(x, float), np.asarray(z, float)
        return _forward_v_many(x, th[:, 0], th[:, 1], th[:, 2], th[:, 3], z, self.p["m0"], self.p["tau"] ** 2)[1:]

    def run(self, x, z, iters=3000, warmup=1500, thin=5):
        """z: the covariate, same length as x, already standardised and causal. Returns draws (draws, chains, 4) =
        (half-life, s, q0, gamma)."""
        x, z, C, rng = np.asarray(x, float), np.asarray(z, float), self.C, self.rng
        assert len(z) == len(x), "the covariate must be the same length as the series"
        self.z = z
        self.p = p = self.hyper(x)
        adapt = self.u is None
        if adapt:
            self.u = np.column_stack([rng.uniform(np.log(2), np.log(500), C),
                                      np.log(np.diff(x).var()) + rng.normal(0, .1, C),
                                      rng.uniform(.02, .6, C), rng.normal(0, .3, C)])
            self.L, self.lam = np.diag([.3, .05, .05, .2]), 1.0
        lp, hist, keep, acc = self.logpost(self.u, x, p), [], [], 0.0
        for i in range(warmup + iters):
            prop = self.u + np.sqrt(self.lam) * rng.standard_normal((C, 4)) @ self.L.T
            lq2 = self.logpost(prop, x, p)
            okm = np.log(rng.random(C)) < lq2 - lp
            self.u[okm], lp[okm] = prop[okm], lq2[okm]
            acc += okm.mean()
            if i < warmup:
                hist.append(self.u.copy())
                if (i + 1) % 100 == 0:
                    self.lam *= np.exp(acc / 100 - .25)
                    acc = 0.0
                    if adapt and 300 <= i + 1 <= warmup // 2 + 300:
                        H = np.concatenate(hist[len(hist) // 2:])
                        self.L = np.linalg.cholesky(np.cov(H.T) * 2.38 ** 2 / 4 + 1e-10 * np.eye(4))
                        self.lam = 1.0
            elif (i - warmup) % thin == 0:
                keep.append(np.column_stack([to_theta(self.u[:, :3]), self.u[:, 3]]))
        return np.array(keep)


@njit(cache=True, error_model="numpy")
def _forward_vv(x, h, s, vv, qv, m0, tau2):
    """`_forward_v` with BOTH variances day-specific: the OU shock variance vv[t] and the centre's qv[t] (both unused at t=0).
    s still sets the initial y_0 ~ N(0, s^2). The precision stays tridiagonal, so the exact O(T) integral is unchanged."""
    T = x.shape[0]
    phi = np.exp(-LOG2 / h)
    ll = -0.5 * (x[0] ** 2 / s ** 2 + m0 ** 2 / tau2 + np.log(s * s) + np.log(tau2) + T * np.log(2 * np.pi))
    l_prev = z_prev = 0.0
    for t in range(T):
        if t == 0:
            d, b = 1 / s ** 2 + 1 / tau2, x[0] / s ** 2 + m0 / tau2
        else:
            r = x[t] - phi * x[t - 1]
            d, b = 1 / qv[t] + 1 / vv[t], r / vv[t]
            ll -= 0.5 * (r * r / vv[t] + np.log(vv[t]) + np.log(qv[t]))
        if t < T - 1:
            d += 1 / qv[t + 1] + phi * phi / vv[t + 1]
            b -= phi * (x[t + 1] - phi * x[t]) / vv[t + 1]
        g = (-(1 / qv[t] + phi / vv[t])) / l_prev if t > 0 else 0.0
        l = np.sqrt(d - g * g)
        z = (b - g * z_prev) / l
        ll += 0.5 * z * z - np.log(l)
        l_prev, z_prev = l, z
    return ll, z_prev / l_prev, 1 / (l_prev * l_prev)


@njit(cache=True, error_model="numpy")
def profile_gamma_delta(x, z, h, s, v0, q0, gammas, deltas):
    """Pooled-profile helper: log p(x | .) over a grid of (gamma, delta), where log q_t = log q0 + gamma z_t governs the
    PERMANENT shock and log v_t = log v0 + delta z_t the TRANSITORY one. delta is the control: if the data merely wants more
    total variance on high-z days (volatility clustering), gamma and delta rise together and gamma carries no
    permanent-versus-transitory information. Returns a (len(gammas), len(deltas)) array."""
    T = x.shape[0]
    out = np.empty((gammas.shape[0], deltas.shape[0]))
    qv = np.empty(T)
    vv = np.empty(T)
    for i in range(gammas.shape[0]):
        for t in range(T):
            qv[t] = q0 * np.exp(gammas[i] * z[t])
        for j in range(deltas.shape[0]):
            for t in range(T):
                vv[t] = v0 * np.exp(deltas[j] * z[t])
            out[i, j] = _forward_vv(x, h, s, vv, qv, 0.0, 1.0)[0]
    return out


@njit(cache=True, error_model="numpy")
def kalman_centre(x, h, s, vv, qv, m0, tau2):
    """The filtered centre for EVERY day in O(T): mean and variance of mu_t given x_1..x_t, with day-specific variances.
    `_forward_vv` gives the same quantity for the last day only; running it on each prefix would be O(T^2).
    State (mu, y) with x_t = mu_t + y_t observed exactly, so the covariance is carried as (a, b, c) = (Var mu, Cov, Var y)."""
    T = x.shape[0]
    phi = np.exp(-LOG2 / h)
    mean = np.empty(T)
    var = np.empty(T)
    # t = 0: priors mu ~ N(m0, tau2), y ~ N(0, s^2), independent; observe x_0 = mu + y
    S = tau2 + s * s
    r = x[0] - m0
    mu_m = m0 + tau2 / S * r
    y_m = x[0] - mu_m                                # y = x_0 - mu, exactly, since x_0 is observed
    a = tau2 - tau2 * tau2 / S
    b = -tau2 * s * s / S
    c = s * s - s * s * s * s / S
    mean[0], var[0] = mu_m, a
    for t in range(1, T):
        y_m = phi * y_m                               # the centre forecasts itself: it is a random walk
        a = a + qv[t]
        b = phi * b
        c = phi * phi * c + vv[t]
        u = a + b                                     # Cov(mu, x_t)
        w = b + c                                     # Cov(y, x_t)
        Sk = u + w                                    # Var(x_t)
        r = x[t] - mu_m - y_m
        mu_m += u * r / Sk
        y_m += w * r / Sk
        a, b, c = a - u * u / Sk, b - u * w / Sk, c - w * w / Sk
        mean[t], var[t] = mu_m, a
    return mean, var


@njit(cache=True, error_model="numpy")
def _forward_K_many(x, Z, h, s, q0, G, D, m0, tau2):
    """`_forward_vv` over parameter arrays with K covariates loading on BOTH variances:
        log v_t = log v0 + G.z_t    (transitory OU shock, v0 = s^2 (1 - phi^2))
        log q_t = log q0 + D.z_t    (permanent centre shock)
    Z is (T, K) and already standardised and causal; G, D are (n, K). Returns loglik, last filtered mean and variance."""
    n, T, K = h.shape[0], x.shape[0], Z.shape[1]
    ll, mean, var = np.empty(n), np.empty(n), np.empty(n)
    vv, qv = np.empty(T), np.empty(T)
    for i in range(n):
        phi = np.exp(-LOG2 / h[i])
        v0 = s[i] * s[i] * (1 - phi * phi)
        for t in range(T):
            gz = 0.0
            dz = 0.0
            for k in range(K):
                gz += G[i, k] * Z[t, k]
                dz += D[i, k] * Z[t, k]
            vv[t] = v0 * np.exp(gz)
            qv[t] = q0[i] * np.exp(dz)
        ll[i], mean[i], var[i] = _forward_vv(x, h[i], s[i], vv, qv, m0, tau2)
    return ll, mean, var


class MultiCovPathMCMC(PathMCMC):
    """The moving-centre model with K observable covariates loading on BOTH variance channels:

        x_t = mu_t + y_t,   y OU(half-life h, stationary sd s),   mu_t = mu_{t-1} + N(0, q_t)
        log v_t = log v0 + gamma.z_t      how NOISY today is   (transitory; v0 = s^2 (1 - phi^2))
        log q_t = log q0 + delta.z_t      how PERMANENT today is

    Sampled in (log h, log V, w, gamma_1..K, delta_1..K), dimension 3 + 2K, with the path integrated out exactly
    (`_forward_K_many`), so nothing about the inference is approximate. gamma and delta are separately meaningful: gamma
    alone is volatility clustering (today's move is bigger but still comes back), delta is the claim that a move sticks.
    Fitting them jointly is what stops a volatility story being read as a permanence story.
    Priors as PathMCMC, plus gamma_k, delta_k ~ N(0, load_sd^2) independently."""

    def __init__(self, chains=16, prior=None, rng=None, load_sd=1.0):
        super().__init__(chains=chains, prior=prior, rng=rng)
        self.load_sd = load_sd

    def logpost(self, u, x, p):
        K = self.K
        inside = (u[:, 2] > 0) & (u[:, 2] < 1)
        uu = np.where(inside[:, None], u, 0.5)
        th = to_theta(uu[:, :3])
        ls, lq = np.log(th[:, 1]), np.log(th[:, 2])
        G, D = u[:, 3:3 + K], u[:, 3 + K:3 + 2 * K]
        ok = (inside & (u[:, 0] >= 0) & (u[:, 0] <= LOGH_MAX) & (np.abs(ls - p["ls0"]) <= 7.5)
              & (np.abs(lq - p["lq0"]) <= 10)
              & (np.abs(G) <= 5 * self.load_sd).all(1) & (np.abs(D) <= 5 * self.load_sd).all(1))
        th = np.where(ok[:, None], th, 1.0)
        z = ok[:, None].astype(float)
        ll = _forward_K_many(x, self.Z, th[:, 0], th[:, 1], th[:, 2],
                             np.ascontiguousarray(G * z), np.ascontiguousarray(D * z), p["m0"], p["tau"] ** 2)[0]
        out = (ll - 0.5 * ((ls - p["ls0"]) / 1.5) ** 2 - 0.5 * ((lq - p["lq0"]) / 2) ** 2
               - 0.5 * ((G ** 2).sum(1) + (D ** 2).sum(1)) / self.load_sd ** 2 + log_jac(uu))
        return np.where(ok & np.isfinite(out), out, -np.inf)

    def centre_K(self, x, Z, th):
        """Mean and variance of TODAY's centre given each draw th (n, 3 + 2K) = (h, s, q0, gamma..., delta...)."""
        K = self.K
        return _forward_K_many(np.asarray(x, float), np.asarray(Z, float), th[:, 0], th[:, 1], th[:, 2],
                               np.ascontiguousarray(th[:, 3:3 + K]), np.ascontiguousarray(th[:, 3 + K:3 + 2 * K]),
                               self.p["m0"], self.p["tau"] ** 2)[1:]

    def run(self, x, Z, iters=3000, warmup=1500, thin=5):
        """Z: (T, K) standardised causal covariates. Returns draws (draws, chains, 3 + 2K) =
        (half-life, s, q0, gamma_1..K, delta_1..K)."""
        x, Z, C, rng = np.asarray(x, float), np.ascontiguousarray(np.asarray(Z, float)), self.C, self.rng
        if Z.ndim == 1:
            Z = np.ascontiguousarray(Z[:, None])
        assert len(Z) == len(x), "the covariates must be the same length as the series"
        self.Z, self.K = Z, Z.shape[1]
        K, dim = self.K, 3 + 2 * Z.shape[1]
        self.p = p = self.hyper(x)
        adapt = self.u is None
        if adapt:
            self.u = np.column_stack([rng.uniform(np.log(2), np.log(500), C),
                                      np.log(np.diff(x).var()) + rng.normal(0, .1, C),
                                      rng.uniform(.02, .6, C), rng.normal(0, .2, (C, 2 * K))])
            self.L, self.lam = np.diag([.3, .05, .05] + [.15] * (2 * K)), 1.0
        lp, hist, keep, acc = self.logpost(self.u, x, p), [], [], 0.0
        for i in range(warmup + iters):
            prop = self.u + np.sqrt(self.lam) * rng.standard_normal((C, dim)) @ self.L.T
            lq2 = self.logpost(prop, x, p)
            okm = np.log(rng.random(C)) < lq2 - lp
            self.u[okm], lp[okm] = prop[okm], lq2[okm]
            acc += okm.mean()
            if i < warmup:
                hist.append(self.u.copy())
                if (i + 1) % 100 == 0:
                    self.lam *= np.exp(acc / 100 - .234)
                    acc = 0.0
                    if adapt and 300 <= i + 1 <= warmup // 2 + 300:
                        H = np.concatenate(hist[len(hist) // 2:])
                        self.L = np.linalg.cholesky(np.cov(H.T) * 2.38 ** 2 / dim + 1e-10 * np.eye(dim))
                        self.lam = 1.0
            elif (i - warmup) % thin == 0:
                keep.append(np.column_stack([to_theta(self.u[:, :3]), self.u[:, 3:]]))
        return np.array(keep)
