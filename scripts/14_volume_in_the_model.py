"""Stage 14 (extension): can the sampler recover how much a covariate drives the PERMANENT part of a move?

Model (project.online.CovPathMCMC): x_t = mu_t + y_t, y OU(half-life h, stationary sd s), mu_t = mu_{t-1} + N(0, q_t),
log q_t = log q0 + gamma z_t, with z a standardised covariate known at time t (standardised log dollar volume in use).
gamma > 0 says heavy-volume days move the centre for good. The path is integrated out exactly (`_forward_v`, verified against
a dense multivariate normal in tests/test_online.py), so only gamma's identifiability is in question here.

A: recovery. Simulate at known gamma (0, 0.5, 1, 2) on T = 504, the formation window we actually use, and ask whether the
   posterior covers the truth and separates it from zero.
B: what it buys. With gamma known to be positive, does the FILTERED CENTRE track the true centre better than the constant-q
   model does? That is the quantity the trading rule uses, so it is the one that matters.
Output: results/extension/tables/volume_recovery.csv
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from project import paths
from project.online import LOG2, CovPathMCMC, PathMCMC

T, HL, S = 504, 20.0, 1.0


def simulate(gamma, q0, seed):
    """z is an AR(1) standard normal (volume is persistent); the centre's innovation variance responds to it."""
    rng = np.random.default_rng(seed)
    z = np.empty(T)
    z[0] = rng.standard_normal()
    for t in range(1, T):
        z[t] = 0.6 * z[t - 1] + np.sqrt(1 - 0.36) * rng.standard_normal()
    qv = q0 * np.exp(gamma * z)
    mu = np.r_[0.0, np.cumsum(rng.normal(0, np.sqrt(qv[1:])))]
    phi = np.exp(-LOG2 / HL)
    y = np.empty(T)
    y[0] = rng.normal(0, S)
    for t in range(1, T):
        y[t] = phi * y[t - 1] + rng.normal(0, S * np.sqrt(1 - phi ** 2))
    return z, mu, mu + y


def one(gamma, q0, seed):
    z, mu, x = simulate(gamma, q0, seed)
    rng = np.random.default_rng(seed + 7)
    th = CovPathMCMC(chains=16, rng=rng).run(x, z, iters=3000, warmup=1500, thin=5).reshape(-1, 4)
    g = th[:, 3]
    lo, hi = np.quantile(g, [.05, .95])
    # B: does the filtered centre improve? compare today's centre from each model at 20 anchors late in the window
    S_cov = CovPathMCMC(chains=16, rng=np.random.default_rng(seed + 8))
    S_con = PathMCMC(chains=16, rng=np.random.default_rng(seed + 9))
    err_cov, err_con = [], []
    for t in range(T - 100, T, 5):
        thc = S_cov.run(x[:t + 1], z[:t + 1], iters=800, warmup=600, thin=4).reshape(-1, 4)
        m1 = S_cov.centre_v(x[:t + 1], z[:t + 1], thc[::8]) if hasattr(S_cov, "centre_v") else None
        tho = S_con.run(x[:t + 1], iters=800, warmup=600, thin=4).reshape(-1, 3)
        m2 = S_con.centre(x[:t + 1], tho[::8])[0]
        err_con.append(np.mean(m2) - mu[t])
        if m1 is not None:
            err_cov.append(np.mean(m1[0]) - mu[t])
    return dict(gamma_true=gamma, q0=q0, seed=seed, gamma_median=np.median(g), gamma_p05=lo, gamma_p95=hi,
                covers=lo <= gamma <= hi, excludes_zero=lo > 0 or hi < 0,
                hl_median=np.median(th[:, 0]), s_median=np.median(th[:, 1]),
                centre_rmse_constant=float(np.sqrt(np.mean(np.array(err_con) ** 2))),
                centre_rmse_covariate=float(np.sqrt(np.mean(np.array(err_cov) ** 2))) if err_cov else np.nan)


if __name__ == "__main__":
    paths.ensure()
    jobs = [(g, (r * S) ** 2, 1000 * k + 100 * i + j) for k, r in enumerate((0.05, 0.15, 0.4))
            for i, g in enumerate((0.0, 1.0, 2.0)) for j in range(6)]
    D = pd.DataFrame(Parallel(n_jobs=8)(delayed(one)(*j) for j in jobs))
    D.round(4).to_csv(paths.EXT_T / "volume_recovery.csv", index=False)
    pd.set_option("display.width", 250)
    D["drift"] = np.sqrt(D.q0).round(3)
    print(D.groupby(["drift", "gamma_true"]).agg(paths_=("seed", "size"), gamma_median=("gamma_median", "median"),
                                      covers=("covers", "mean"), excludes_zero=("excludes_zero", "mean"),
                                      hl=("hl_median", "median"), s=("s_median", "median"),
                                      rmse_constant=("centre_rmse_constant", "median"),
                                      rmse_covariate=("centre_rmse_covariate", "median")).round(3).to_string())
    print("\n'drift' is sqrt(q0): how far the centre wanders per day in units of s, at z = 0.")
