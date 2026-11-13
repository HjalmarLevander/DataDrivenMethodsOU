"""Stage 8 (extension, simulation only): MCMC with the centre as its own process (online.PathMCMC).

x_t = mu_t + y_t, y OU with half-life 20 and s = 1. Three worlds for the true centre:
  fixed  mu = 0                     drift  mu random walk, sd 0.1 s per day
  jumps  mu jumps +-2 s, on average every 300 days
For T = 750 and 2000 days, 10 paths each: does the 90% band for mu_t cover the true path, how wide is it, and is the
truth inside the 90% intervals for the half-life and sqrt(q)? Smoothed path (all T days used): a check of the
estimator, not a trading signal. Output: results/extension/tables/moving_centre.csv
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from project import paths
from project.online import PathMCMC, ess, rhat

HL, PATHS = 20, 10


def one(world, T, seed):
    rng = np.random.default_rng(seed)
    phi = np.exp(-np.log(2) / HL)
    mu = {"fixed": np.zeros(T), "drift": np.cumsum(rng.normal(0, .1, T)),
          "jumps": np.cumsum((rng.random(T) < 1 / 300) * rng.choice([-2.0, 2.0], T))}[world]
    y = np.empty(T); y[0] = rng.standard_normal()
    for t in range(1, T):
        y[t] = phi * y[t - 1] + np.sqrt(1 - phi ** 2) * rng.standard_normal()
    S = PathMCMC(rng=rng)
    TH = S.run(mu + y, iters=10000, warmup=2000, thin=10)
    th = TH.reshape(-1, 3)
    M = S.paths(mu + y, th[np.linspace(0, len(th) - 1, 400).astype(int)])
    lo, hi = np.quantile(M, [.05, .95], 0)
    h5, h95 = np.quantile(th[:, 0], [.05, .95])
    q5, q50, q95 = np.sqrt(np.quantile(th[:, 2], [.05, .5, .95]))
    return dict(world=world, T=T, cover90_mu_path=((lo <= mu) & (mu <= hi)).mean(), band_width_s=(hi - lo).mean(),
                rmse_mu=np.sqrt(((np.median(M, 0) - mu) ** 2).mean()),
                hl_median=np.median(th[:, 0]), hl_in_90=h5 <= HL <= h95, hl_90_width_ratio=h95 / h5,
                sqrt_q_median=q50, sqrt_q_5=q5, sqrt_q_95=q95, rhat_max=max(rhat(np.log(TH[..., i])) for i in range(3)),
                ess_min=min(ess(np.log(TH[..., i])) for i in range(3)))


if __name__ == "__main__":
    paths.ensure()
    jobs = [(w, T, 100 * i + j) for i, (w, T) in enumerate([(w, T) for w in ("fixed", "drift", "jumps") for T in (750, 2000)])
            for j in range(PATHS)]
    D = pd.DataFrame(Parallel(n_jobs=-1)(delayed(one)(*j) for j in jobs))
    D.round(4).to_csv(paths.EXT_T / "moving_centre.csv", index=False)
    print(D.groupby(["world", "T"], sort=False).agg(
        cover90_mu_path=("cover90_mu_path", "mean"), band_width_s=("band_width_s", "median"), rmse_mu=("rmse_mu", "median"),
        hl_median=("hl_median", "median"), hl_in_90=("hl_in_90", "mean"), hl_90_width_ratio=("hl_90_width_ratio", "median"),
        sqrt_q_median=("sqrt_q_median", "median"), sqrt_q_5=("sqrt_q_5", "median"), sqrt_q_95=("sqrt_q_95", "median"),
        rhat_max=("rhat_max", "max"), ess_min=("ess_min", "min")).round(3).to_string())
