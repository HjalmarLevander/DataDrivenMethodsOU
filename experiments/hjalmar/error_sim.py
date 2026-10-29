"""Where does the estimation error come from?  Per-path estimates on simulated OU windows, for the error analysis.

Designs: half-life 5 / 20 / 60 x window 126 / 252 / 504 (so kappa*T, the number of reversion times in the window, runs
1.5 - 70), scale $5, centre $20, cost $0.05, 200 paths each. Per path, the truth and:
  mle      joint exact-transition MLE (the baseline)
  fixed    centre fixed at the window mean, same priors on (log h, log s), exact 2-D grid
  joint    the proposal: MH on (log h, log s, mu), conditional on the first observation, mu ~ N(mu_dev, (5 s_dev)^2)
  exact    the same, plus the first observation's stationary density N(y0; mu, s^2)  (exact / unconditional likelihood)
  joint_w2, joint_w10   prior sd of mu 2 s_dev and 10 s_dev instead of 5 (half-life 20 and 60, window 252 only)
Recorded: log errors of kappa, s and the daily volatility sigma_d = s sqrt(1 - e^{-2 kappa}); mu error in units of s; m* error;
90% coverage of kappa, s, mu, m* and the upper boundary; convergence; and window features (how far the window drifted).
"""
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import ouspread.models.mcmc.metropolis as mh
from ouspread.core.bertram import m_star
from ouspread.core.ou import kappa_from_half_life
from ouspread.simulate.calibration import fixed_centre, wq

MU, SCALE, COST, PATHS = 20.0, 5.0, 0.05, 200
_lp = mh.log_post


def variant(name):
    """Swap the module's log posterior for this worker call: the sampler code itself is untouched."""
    if name == "exact":
        def lp(z, stats, mu_dev, s_dev):
            s, mu = np.exp(z[..., 1]), z[..., 2]
            return _lp(z, stats, mu_dev, s_dev) - 0.5 * np.log(2 * np.pi * s * s) - 0.5 * (stats["shift"] - mu) ** 2 / (s * s)
        return lp
    if name.startswith("joint_w"):
        w = float(name[7:])
        def lp(z, stats, mu_dev, s_dev):
            return (_lp(z, stats, mu_dev, s_dev) + 0.5 * ((z[..., 2] - mu_dev) / (5 * s_dev)) ** 2
                    - 0.5 * ((z[..., 2] - mu_dev) / (w * s_dev)) ** 2)
        return lp
    return _lp


def one(hl, n, seed, variants):
    rng = np.random.default_rng(seed); k = kappa_from_half_life(hl); phi = np.exp(-k)
    x = np.empty(n + 1); x[0] = rng.normal(0, SCALE); e = rng.normal(0, SCALE * np.sqrt(1 - phi * phi), n + 1)
    for t in range(1, n + 1): x[t] = phi * x[t - 1] + e[t]
    y = MU + x[:-1]
    sd_true = SCALE * np.sqrt(1 - phi * phi); mt = float(m_star(SCALE, COST))
    r = dict(hl=hl, window=n, seed=seed, kT=n * k, mean_err=(y.mean() - MU) / SCALE, sd_ratio=y.std() / SCALE,
             drift=(y[-1] - y[0]) / SCALE, start_dev=(y[0] - MU) / SCALE)
    m = mh.JointMLE().fit(y, None); km, sm, mum = float(m.kappa[0]), float(m.s[0]), float(m.mu[0])
    r |= dict(mle_lk=np.log(km / k), mle_ls=np.log(sm / SCALE), mle_lsd=np.log(sm * np.sqrt(1 - np.exp(-2 * km)) / sd_true),
              mle_mu=(mum - MU) / SCALE, mle_mstar=float(m_star(sm, COST)) / mt - 1)
    fx = fixed_centre(y, SCALE); w = fx["w"]
    kf, sf = wq(fx["kappa"], w, 0.5), wq(fx["s"], w, 0.5)
    r |= dict(fixed_lk=np.log(kf / k), fixed_ls=np.log(sf / SCALE), fixed_mu=(y.mean() - MU) / SCALE,
              fixed_mstar=float(m_star(sf, COST)) / mt - 1,
              fixed_upper_cov=bool(wq(fx["mu"] + m_star(fx["s"], COST), w, 0.05) <= MU + mt <= wq(fx["mu"] + m_star(fx["s"], COST), w, 0.95)))
    for v in variants:
        mh.log_post = variant(v)
        try:
            est = mh.JointMH(n_draws=4000, mu_dev=MU, s_dev=SCALE, cost=COST); p = est.fit(y, np.random.default_rng(seed + 7)); d = est.diagnostics()
        finally:
            mh.log_post = _lp
        ms = m_star(p.s, COST); hlp = np.log(2) / p.kappa
        sd_d = p.s * np.sqrt(1 - np.exp(-2 * p.kappa))
        cov = lambda a, t: bool(np.quantile(a, 0.05) <= t <= np.quantile(a, 0.95))
        r |= {f"{v}_lk": np.log(np.median(p.kappa) / k), f"{v}_ls": np.log(np.median(p.s) / SCALE),
              f"{v}_lsd": np.log(np.median(sd_d) / sd_true), f"{v}_mu": (np.median(p.mu) - MU) / SCALE,
              f"{v}_mstar": float(np.median(ms)) / mt - 1, f"{v}_sd_logk": float(np.std(np.log(p.kappa))),
              f"{v}_sd_mu": float(np.std(p.mu)) / SCALE, f"{v}_U": float(np.std(ms) / np.mean(ms)),
              f"{v}_tail": float(np.mean(hlp > 4 * hl)), f"{v}_conv": d["converged"],
              f"{v}_cov_k": cov(p.kappa, k), f"{v}_cov_s": cov(p.s, SCALE), f"{v}_cov_mu": cov(p.mu, MU),
              f"{v}_cov_m": cov(ms, mt), f"{v}_cov_upper": cov(p.mu + ms, MU + mt)}
    return r


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "."
    jobs = [(hl, n, 30_000 + 1000 * i + j, ["joint", "exact"] + (["joint_w2", "joint_w10"] if n == 252 and hl in (20, 60) else []))
            for i, (hl, n) in enumerate([(h, n) for h in (5, 20, 60) for n in (126, 252, 504)]) for j in range(PATHS)]
    rows = Parallel(n_jobs=-1)(delayed(one)(*a) for a in jobs)
    pd.DataFrame(rows).to_csv(f"{out}/error_sim.csv", index=False)
