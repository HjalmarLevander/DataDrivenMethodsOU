"""The proposal's statistical-validity study (Section 5, H1): does the joint posterior's uncertainty mean what it says?

Core designs: half-life 5 / 20 / 60 sessions x window 126 / 252 / 504, stationary scale $5 (and $2), centre $20, cost $0.05.
Prior constants are set per design before simulating (mu_dev = 20, s_dev = scale). For each path:
  joint   the proposal's MH posterior over (log h, log s, mu)
  fixed   the same priors on (log h, log s) with the centre fixed at the window mean (exact 2-D quadrature)
  mle     the joint exact-transition MLE (the baseline's point estimate)
Scored: coverage of 90% intervals (5%-95%) for kappa, s, mu, m*, mu - m*, mu + m*; |error| of the median / MLE m*; sampler
non-convergence; and, at the window's last session, whether the baseline would enter and whether the filter at
(p0, u0) = (0.90, 0.50) would accept.  Stress designs (base scale, half-life 20, window 252):
  rw     random walk with the base design's daily volatility: no OU threshold exists, so only entry/acceptance rates count
  jumps  OU with compound-Poisson jumps (1 per 50 sessions, size N(0, (1.5 s)^2)) added to the state; truth s is the
         stationary sd including jumps
  drift  half-life ramps 20 -> 60 across the window; truth is the END-of-window value
"""
from __future__ import annotations

import numpy as np

from ..core.bertram import m_star
from ..core.ou import gap_stats, kappa_from_half_life, ou_loglik
from ..models.mcmc.metropolis import JointMH, JointMLE

MU, COST, P0, U0 = 20.0, 0.05, 0.90, 0.50
LOGH = np.linspace(0.0, np.log(2000.0), 160)


def simulate(design: str, hl: float, window: int, scale: float, rng) -> tuple[np.ndarray, dict]:
    n = window + 1                                                 # the last session is where entry is evaluated
    if design == "rw":
        phi = np.exp(-kappa_from_half_life(hl)); sd = scale * np.sqrt(1 - phi ** 2)
        return MU + np.cumsum(rng.normal(0, sd, n)), {}
    k = np.full(n + 600, kappa_from_half_life(hl))
    if design == "drift":
        k[600:] = kappa_from_half_life(np.linspace(hl, 3 * hl, n))
    phi = np.exp(-k); x = np.empty(n + 600); x[0] = rng.normal(0, scale)
    e = rng.normal(0, scale * np.sqrt(1 - phi ** 2))
    jump = (rng.random(n + 600) < 1 / 50) * rng.normal(0, 1.5 * scale, n + 600) if design == "jumps" else 0 * e
    for t in range(1, n + 600):
        x[t] = phi[t] * x[t - 1] + e[t] + jump[t]
    s_true = scale if design != "jumps" else np.sqrt(scale ** 2 + (1 / 50) * (1.5 * scale) ** 2 / (1 - phi[-1] ** 2))
    return MU + x[600:], {"kappa": float(k[-1]), "s": float(s_true), "mu": MU}


def fixed_centre(y, s_dev):
    """(log h, log s) posterior with mu = window mean, same priors as the joint model; exact on a 160 x 160 grid."""
    st = gap_stats(y); c = y.mean(); ls = np.log(y.std()) + np.linspace(-1.5, 3.0, 160)
    H, S = np.meshgrid(LOGH, ls, indexing="ij")
    lp = ou_loglik(st, np.log(2) / np.exp(H), np.exp(S), c) - 0.5 * ((S - np.log(s_dev)) / 1.5) ** 2
    w = np.exp(lp - lp.max()).ravel(); w /= w.sum()
    return {"kappa": np.log(2) / np.exp(H).ravel(), "s": np.exp(S).ravel(), "mu": np.full(w.size, c), "w": w}


def wq(x, w, p):
    o = np.argsort(x); cw = np.cumsum(w[o]); return x[o][np.minimum(np.searchsorted(cw, p), len(x) - 1)]


def one_path(design, hl, window, scale, seed):
    rng = np.random.default_rng(seed); y, truth = simulate(design, hl, window, scale, rng)
    fit, S = y[:-1], y[-1]                                         # fit on the window, decide at the next close
    mle = JointMLE().fit(fit, None); mu0, s0 = float(mle.mu[0]), float(mle.s[0]); m0 = float(m_star(s0, COST))
    est = JointMH(n_draws=2000, mu_dev=MU, s_dev=scale, cost=COST); p = est.fit(fit, np.random.default_rng(seed + 1)); d = est.diagnostics()
    q = -np.sign(S - mu0); base = abs(S - mu0) >= m0 and abs(S - mu0) < 4 * s0
    m = m_star(p.s, COST); pdir = np.mean(S <= p.mu - m) if q > 0 else np.mean(S >= p.mu + m)
    row = dict(design=design, hl=hl, window=window, scale=scale, seed=seed, converged=d["converged"], rhat=d["worst_rhat"],
               ess=min(d["worst_ess_bulk"], d["worst_ess_tail"]), base_enter=bool(base),
               filter_enter=bool(base and d["converged"] and np.std(m) / np.mean(m) <= U0 and pdir >= P0))
    if not truth:
        return row
    mt = float(m_star(truth["s"], COST))
    tv = {"kappa": truth["kappa"], "s": truth["s"], "mu": MU, "m*": mt, "lower": MU - mt, "upper": MU + mt}
    fx = fixed_centre(fit, scale); fm = m_star(fx["s"], COST)
    draws = {"joint": ({"kappa": p.kappa, "s": p.s, "mu": p.mu, "m*": m, "lower": p.mu - m, "upper": p.mu + m}, None),
             "fixed": ({"kappa": fx["kappa"], "s": fx["s"], "mu": fx["mu"], "m*": fm, "lower": fx["mu"] - fm, "upper": fx["mu"] + fm}, fx["w"])}
    for name, (dr, w) in draws.items():
        w = np.full(len(dr["s"]), 1 / len(dr["s"])) if w is None else w
        for k, v in dr.items():
            lo, med, hi = (wq(v, w, a) for a in (0.05, 0.5, 0.95))
            row[f"{name}_{k}_cov"] = bool(lo <= tv[k] <= hi); row[f"{name}_{k}_width"] = float(hi - lo)
        row[f"{name}_mstar_err"] = float(wq(dr["m*"], w, 0.5) / mt - 1)
    row["mle_mstar_err"] = m0 / mt - 1
    return row


def run(scales=(5.0, 2.0), hls=(5, 20, 60), windows=(126, 252, 504), paths=500, seed=20261015, n_jobs=-1):
    from joblib import Parallel, delayed
    jobs = [("ou", hl, w, sc) for sc in scales for hl in hls for w in windows]
    jobs += [(d, 20, 252, scales[0]) for d in ("rw", "jumps", "drift")]
    return Parallel(n_jobs=n_jobs)(delayed(one_path)(d, hl, w, sc, seed + 1000 * j + i)
                                   for j, (d, hl, w, sc) in enumerate(jobs) for i in range(paths))
