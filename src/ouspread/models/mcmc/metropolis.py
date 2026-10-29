"""Metropolis-Hastings for the proposal's joint model (Section 3, Step 1).

likelihood="conditional" is the submitted specification; "exact" adds the first observation's stationary density
(DECISIONS 2026-10-21: adopted as the default in backtest.proposal.Config after the error analysis).

Samples z = (log h, log s, mu), h = log(2)/kappa the half-life in sessions, from

    log h ~ Uniform(log 1, log 2000),   log(s / s_dev) ~ N(0, 1.5^2),   mu ~ N(mu_dev, (5 s_dev)^2)

times the exact conditional OU likelihood on RAW levels with the observed session gaps (core.ou.ou_loglik). mu_dev, s_dev
are frozen per spread type from 2010-2017 (data.pull.prior_constants); without them the window's own mean and sd are used,
which is only for synthetic tests.

Sampler: four chains from dispersed starts around the MLE, symmetric Gaussian random-walk proposals accepted with the
posterior density ratio. The walk runs in (log h, log sigma_d, mu) -- a unit-Jacobian shear of z, so the same posterior --
and one proposal in five is 3x wider; together they fix the under-sampled long half-life tail that R-hat and ESS do not
flag (tests/test_mcmc.py, exact case). During warm-up only, the proposal covariance is re-estimated from the pooled warm-up draws
and scaled toward 23% acceptance; it is then frozen. Diagnostics (models/mcmc/diagnostics.py): rank-normalised split R-hat
and bulk/tail ESS for log h, log s, mu and -- when a cost is given -- m* and both boundaries mu -+ m*. If any R-hat >= 1.01 or
ESS <= 400, sampling is extended once to twice the length; if it still fails, diagnostics()["converged"] is False and the
rule must abstain.
"""
from __future__ import annotations

import numpy as np

from ...core.bertram import m_star
from ...core.ou import decay_weights, gap_stats, ou_loglik
from ..base import Estimator, Posterior
from ..registry import register
from .diagnostics import summarise

LOG2 = np.log(2.0)
LOGH = (0.0, np.log(2000.0))


def log_prior(z, mu_dev, s_dev, prior_sd=1.5, mu_scale=5.0):
    lh, ls, mu = z[..., 0], z[..., 1], z[..., 2]
    lp = -0.5 * ((ls - np.log(s_dev)) / prior_sd) ** 2 - 0.5 * ((mu - mu_dev) / (mu_scale * s_dev)) ** 2
    return np.where((lh >= LOGH[0]) & (lh <= LOGH[1]), lp, -np.inf)


def log_post(z, stats, mu_dev, s_dev):
    lh, ls, mu = z[..., 0], z[..., 1], z[..., 2]
    lp = log_prior(z, mu_dev, s_dev)
    ok = np.isfinite(lp)
    ll = ou_loglik(stats, LOG2 / np.exp(np.where(ok, lh, 1.0)), np.exp(ls), mu)
    return np.where(ok, lp + ll, -np.inf)


def log_init(z, stats):
    """The first observation's stationary density N(y0; mu, s^2): adding it turns the conditional likelihood into the exact
    (unconditional) one. It keeps mu identified as kappa -> 0, which removes most of the slow-reversion overshoot
    (report/research_log/ERROR_ANALYSIS.md section 2)."""
    s, mu = np.exp(z[..., 1]), z[..., 2]
    return stats.get("w0", 1.0) * (-0.5 * np.log(2 * np.pi * s * s) - 0.5 * (stats["shift"] - mu) ** 2 / (s * s))


def _profile(stats, logh, exact):
    """Profile log-likelihood over log h: for a given kappa the best mu and s have closed forms (weighted least squares),
    so the 3-D maximisation is 1-D. Returns (loglik, mu, s) on the array `logh`. Uses the grouped (weighted) statistics."""
    k = LOG2 / np.exp(np.asarray(logh, float)); w0 = stats.get("w0", 1.0) if exact else 0.0
    A, B, C, L, W = w0 + 0 * k, 0 * k, 0 * k, 0 * k, w0 + 0 * k        # first observation is 0 in the shifted coordinates
    for d, (n, Sa, Sb, Saa, Sbb, Sab) in stats["by_gap"].items():
        f = np.exp(-k * d); c, g = 1 - f * f, 1 - f
        A, B = A + n * g * g / c, B + g * (Sb - f * Sa) / c
        C, L, W = C + (Sbb - 2 * f * Sab + f * f * Saa) / c, L + n * np.log(c), W + n
    mu = B / A; s2 = np.maximum(C - B * mu, 1e-300) / W
    return -0.5 * (W * np.log(2 * np.pi * s2) + L + W), mu + stats["shift"], np.sqrt(s2)


def joint_mle(stats, y=None, exact=False, n_grid=2001):
    """Exact-transition MLE of (log h, log s, mu) on the half-life support [1, 2000] sessions: global and deterministic.
    The likelihood is profiled to one dimension (log h), searched on a fine grid, then refined between the grid neighbours.
    The earlier 3-D L-BFGS search was ill-posed on slow-reversion windows -- a flat ridge in (h, s, mu) -- and stopped
    wherever floating-point noise left it (DECISIONS 2026-10-21). exact=True adds the first observation's stationary density."""
    from scipy.optimize import minimize_scalar
    g = np.linspace(*LOGH, n_grid); i = int(np.argmax(_profile(stats, g, exact)[0]))
    lo, hi = g[max(i - 1, 0)], g[min(i + 1, n_grid - 1)]
    r = minimize_scalar(lambda x: -float(_profile(stats, x, exact)[0]), bounds=(lo, hi), method="bounded", options={"xatol": 1e-10})
    lh = r.x if -r.fun >= _profile(stats, g[i], exact)[0] else g[i]
    _, mu, s = _profile(stats, lh, exact)
    return np.array([lh, np.log(float(s)), float(mu)])


class JointMH(Estimator):
    """The proposal's estimator. fit(y, rng, gaps=None) takes the RAW window (levels, not centred)."""

    name, joint = "mcmc", True

    def __init__(self, n_draws=1000, seed=None, mu_dev=None, s_dev=None, cost=None, n_chains=4, warmup=2000, iters=20000,
                 likelihood="conditional", decay=None):
        super().__init__(n_draws=n_draws, seed=seed); self.decay = decay      # decay: half-life (sessions) of observation weights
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
        to_z = lambda u: np.stack([u[..., 0], u[..., 1] - 0.5 * np.log(-np.expm1(-2 * LOG2 / np.exp(u[..., 0]))), u[..., 2]], -1)
        u_mle = np.array([z_mle[0], z_mle[1] + 0.5 * np.log(-np.expm1(-2 * LOG2 / np.exp(z_mle[0]))), z_mle[2]])
        u = u_mle + rng.uniform(-1, 1, (C, 3)) * np.array([1.0, 0.1, 1.5 * scale])           # dispersed starts
        u[:, 0] = np.clip(u[:, 0], *LOGH)
        post = lambda v: (lambda z: log_post(z, stats, mu_dev, s_dev) + (log_init(z, stats) if self.exact else 0.0))(to_z(v))
        lp = post(u)
        cov, lam = np.diag([0.3, 0.02, 0.3 * scale]) ** 2, 1.0
        L, keep, acc, hist = np.linalg.cholesky(cov), np.empty((C, iters, 3)), 0, []
        for it in range(warmup + iters):
            jump = np.where(rng.random(C) < 0.2, 3.0, 1.0)[:, None]                  # 1 in 5 proposals 3x wider (symmetric)
            prop = u + jump * np.sqrt(lam) * rng.standard_normal((C, 3)) @ L.T
            lq = post(prop)
            ok = np.log(rng.random(C)) < lq - lp
            u[ok], lp[ok] = prop[ok], lq[ok]
            if it < warmup:
                hist.append(u.copy())
                lam *= np.exp((ok.mean() - 0.23) / np.sqrt(it + 1))                    # Robbins-Monro scale toward 23%
                if it % 100 == 99 and it >= 199:                                       # covariance from pooled warm-up draws
                    h = np.concatenate(hist[len(hist) // 2:]); cov = 2.38 ** 2 / 3 * np.cov(h.T) + 1e-10 * np.eye(3)
                    L, lam = np.linalg.cholesky(cov), 1.0
            else:
                keep[:, it - warmup], acc = to_z(u), acc + ok.mean()
        return keep, acc / iters

    def fit(self, y, rng, gaps=None):
        y = np.asarray(y, float); stats = gap_stats(y, gaps, None if self.decay is None else decay_weights(len(y), self.decay))
        mu_dev = y.mean() if self.mu_dev is None else self.mu_dev
        s_dev = y.std() if self.s_dev is None else self.s_dev
        z_mle = joint_mle(stats, y, self.exact); scale = float(np.exp(z_mle[1]))
        for attempt, mult in enumerate((1, 2)):
            keep, acc = self._run(stats, mu_dev, s_dev, z_mle, scale, rng, self.warmup, self.iters * mult)
            named = {"log_h": keep[..., 0], "log_s": keep[..., 1], "mu": keep[..., 2]}
            if self.cost is not None:
                m = m_star(np.exp(keep[..., 1]).ravel(), self.cost).reshape(keep.shape[:2])
                named |= {"m_star": m, "lower": keep[..., 2] - m, "upper": keep[..., 2] + m}
            d = summarise(named); w = d["worst"]
            ok = w["rhat"] < 1.01 and w["ess_bulk"] > 400 and w["ess_tail"] > 400
            if ok: break
        self._diag = {"converged": bool(ok), "attempts": attempt + 1, "acceptance": float(acc), **{f"worst_{k}": v for k, v in w.items()},
                      "per_quantity": d}
        flat = keep.reshape(-1, 3); idx = np.linspace(0, len(flat) - 1, self.n_draws).astype(int)
        flat = flat[idx]
        return Posterior(kappa=LOG2 / np.exp(flat[:, 0]), s=np.exp(flat[:, 1]), mu=flat[:, 2])

    def diagnostics(self):
        return dict(self._diag)


class JointMLE(Estimator):
    """Exact-transition MLE of the joint model: the proposal's point-estimate baseline. Takes the RAW window."""

    name, joint = "mle_joint", True

    def __init__(self, n_draws=1, seed=None, likelihood="conditional", decay=None):
        super().__init__(n_draws=1, seed=seed); self.exact, self.decay = likelihood == "exact", decay

    def fit(self, y, rng, gaps=None):
        y = np.asarray(y, float); z = joint_mle(gap_stats(y, gaps, None if self.decay is None else decay_weights(len(y), self.decay)), y, self.exact)
        return Posterior(kappa=np.array([LOG2 / np.exp(z[0])]), s=np.array([np.exp(z[1])]), mu=np.array([z[2]]))


register("mcmc", JointMH)
register("mle_joint", JointMLE)
