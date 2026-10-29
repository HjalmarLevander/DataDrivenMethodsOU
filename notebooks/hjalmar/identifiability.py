"""Can one price series tell a drifting centre from a slow stretch? (pre-registered, DECISIONS 2026-10-24, identifiability (a) and (b))

Daily changes of X = mu + chi have spectrum  f(w) = tau^2 + sigma_d^2 |1 - e^{-iw}|^2 / |1 - phi e^{-iw}|^2 : the centre adds a flat floor, the
stretch a hump that vanishes as w -> 0. The two differ only at frequencies below ~kappa, i.e. on time scales longer than the half-life, and a
window of T sessions holds only ~kappa T / pi such frequencies. And when the floor dominates, the hump is what becomes invisible.
(a) Exact: expected LR of "drifting centre" against the best constant-centre OU = 2 min KL between the Gaussian laws of the T - 1 daily changes
    (Toeplitz covariances); power ~ Phi(sqrt(ncp) - 1.645). Deviations logged in DECISIONS: the pre-registered local Fisher formula at tau = 0
    overstates power away from 0, and the Whittle approximation understates it ~10x near a unit root; the exact KL matches (b).
(b) Simulation: LR profiled on an absolute grid (tau / sigma_d), null quantile simulated; and the pre-registered posterior's view of the drift.
Usage: python identifiability.py
"""
import numpy as np
from joblib import Parallel, delayed
from scipy.linalg import cho_factor, cho_solve, toeplitz
from scipy.optimize import minimize_scalar
from scipy.stats import norm

from ouspread.core.ou import kappa_from_half_life, simulate_ou
from ouspread.data.pull import REPO_ROOT
from ouspread.models import moving_centre as mc

OUT, HS, RS = [], (10, 20, 40, 80, 160), (0.25, 0.5, 1, 2, 4, 8)
say = lambda s: (print(s), OUT.append(s))
RHO = np.r_[0, np.logspace(-3, 1, 41)]                          # tau / sigma_d


def acov(h, tau2, n):
    """Autocovariance of daily changes, s = 1: centre white noise tau^2 plus the differenced OU."""
    phi = np.exp(-np.log(2) / h); g = -(1 - phi) ** 2 * phi ** np.arange(-1, n - 1.0); g[0] = tau2 + 2 * (1 - phi); return g


def ncp(h, r, T):
    """2 min KL(drifting centre || constant-centre OU) and the pseudo-true constant-centre half-life."""
    n = T - 1; S1 = toeplitz(acov(h, r * r / 252, n)); ld1 = np.linalg.slogdet(S1)[1]
    def kl(lh):
        c = cho_factor(toeplitz(acov(np.exp(lh), 0.0, n))); s0 = np.trace(cho_solve(c, S1)) / n
        return 0.5 * (n * np.log(s0) + 2 * np.log(np.diag(c[0])).sum() - ld1)
    m = minimize_scalar(kl, bounds=(0, np.log(20000)), method="bounded"); return 2 * m.fun, np.exp(m.x)


def profile_ll(x):
    """Profile log-likelihood on (log h) x (tau / sigma_d), sigma_d out analytically."""
    g = np.ones(len(x)); out = np.empty((len(mc.LOGH), len(RHO)))
    for i, lh in enumerate(mc.LOGH):
        k = np.log(2) / np.exp(lh); c = np.sqrt(252 * -np.expm1(-2 * k))
        for j, rho in enumerate(RHO):
            q, L, n, *_ = mc.kf(x, g, k, rho * c); out[i, j] = -0.5 * n * np.log(q / n) - 0.5 * L
    return out


def one(T, r, seed):
    rng = np.random.default_rng(seed); x = simulate_ou(T, kappa_from_half_life(40), 1.0, rng) + np.cumsum(rng.normal(0, r / np.sqrt(252), T))
    ll = profile_ll(x); p = mc.posterior(x)
    tau = np.sqrt(252) * p["r"][None, :] * np.exp(mc._logs(p["logh"][:, None], p["lsd"])) / np.sqrt(252)   # centre's yearly random-walk sd, data units
    o = np.argsort(tau.ravel()); cw = np.cumsum(p["w"].ravel()[o])
    return 2 * (ll[:, 1:].max() - ll[:, 0].max()), tau.ravel()[o][np.searchsorted(cw, 0.5)], p["w"].sum(0) @ p["r"]


say("(a) exact Gaussian KL, s = 1: power to detect a drifting centre (one-sided 5%) by its yearly random-walk sd r (stretch sds); "
    "[in brackets: the half-life a constant-centre fit reports instead]")
for T in (252, 1000, 4000):
    say(f"T = {T}:  half-life | " + " ".join(f"{'r=' + str(r):<13}" for r in RS))
    for h in HS:
        cells = Parallel(n_jobs=-1)(delayed(ncp)(h, r, T) for r in RS)
        say(f"            {h:7d} | " + " ".join(f"{norm.cdf(np.sqrt(max(c, 0)) - 1.645):4.0%} [{hh:5.0f}]  " for c, hh in cells))

say("\n(b) simulation, half-life 40, s = 1, 200 windows per cell: LR test (null 95% quantile simulated); posterior medians of the centre's yearly sd (data units)")
for T in (252, 1000):
    res = {r: np.array(Parallel(n_jobs=-1)(delayed(one)(T, r, [T, int(r * 8), i]) for i in range(200))) for r in (0.0, 0.5, 1.0, 2.0, 4.0)}
    crit = np.quantile(res[0.0][:, 0], 0.95); say(f"T = {T}: null LR 95% quantile {crit:.2f}")
    for r, a in res.items():
        say(f"   true r = {r:3.1f}: LR power {np.mean(a[:, 0] > crit):4.0%} (exact KL {norm.cdf(np.sqrt(max(ncp(40, max(r, 1e-9), T)[0], 0)) - 1.645):4.0%})"
            f" | posterior median yearly centre sd {np.median(a[:, 1]):5.2f}, posterior mean r (relative to s) {np.median(a[:, 2]):.2f} (prior mean 0.80)")

d = REPO_ROOT / "results" / "20261024_truth_sim"; d.mkdir(parents=True, exist_ok=True); (d / "identifiability.txt").write_text("\n".join(OUT) + "\n")
