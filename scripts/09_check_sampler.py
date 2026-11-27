"""Stage 9 (extension, check): simulation-based calibration of the moving-centre MCMC (online.PathMCMC).

Draw theta from the prior, simulate 300 days, run the sampler, and record the rank of the true value among 199 thinned
posterior draws. If the sampler targets the right posterior, every rank is uniform on 0..199 (Talts et al. 2018).
Checked: half-life, s, q, the permanent share w = q / (sigma_d^2 + q), today's centre mu_T (what trading uses) and mu_150.
Output: results/extension/tables/sbc.csv (ranks), sbc_summary.csv, figures/sbc.png
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import chisquare

from project import paths
from project import plotting as P
from project.online import LOG2, LOGH_MAX, PathMCMC

T, N, L = 300, 500, 199
PRIOR = dict(m0=0.0, tau=5.0, ls0=0.0, lq0=np.log(0.05 ** 2))


def one(seed):
    rng = np.random.default_rng(seed)
    while True:                                                        # the prior, truncated as in the sampler
        lh, ls, lq = rng.uniform(0, LOGH_MAX), rng.normal(PRIOR["ls0"], 1.5), rng.normal(PRIOR["lq0"], 2)
        if abs(ls - PRIOR["ls0"]) <= 7.5 and abs(lq - PRIOR["lq0"]) <= 10:
            break
    h, s, q = np.exp(lh), np.exp(ls), np.exp(lq)
    phi = np.exp(-LOG2 / h)
    mu = rng.normal(PRIOR["m0"], PRIOR["tau"]) + np.r_[0, np.cumsum(rng.normal(0, np.sqrt(q), T - 1))]
    y = np.empty(T)
    y[0] = rng.normal(0, s)
    for t in range(1, T):
        y[t] = phi * y[t - 1] + rng.normal(0, s * np.sqrt(1 - phi ** 2))
    x = mu + y
    S = PathMCMC(chains=16, prior=PRIOR, rng=rng)
    th = S.run(x, iters=5000, warmup=2000, thin=5).reshape(-1, 3)
    th = th[np.linspace(0, len(th) - 1, L).astype(int)]
    m, v = S.centre(x, th)
    mu_T = m + np.sqrt(v) * rng.standard_normal(L)
    mu_mid = S.paths(x, th)[:, 150]
    w_of = lambda h_, s_, q_: q_ / (s_ ** 2 * -np.expm1(-2 * LOG2 / h_) + q_)
    truth = dict(half_life=h, s=s, q=q, w=w_of(h, s, q), mu_T=mu[-1], mu_150=mu[150])
    draws = dict(half_life=th[:, 0], s=th[:, 1], q=th[:, 2], w=w_of(*th.T), mu_T=mu_T, mu_150=mu_mid)
    return {k: int((draws[k] < truth[k]).sum()) for k in truth} | dict(seed=seed, true_half_life=h, true_w=truth["w"])


if __name__ == "__main__":
    paths.ensure()
    R = pd.DataFrame(Parallel(n_jobs=-1)(delayed(one)(i) for i in range(N)))
    R.to_csv(paths.EXT_T / "sbc.csv", index=False)
    keys = ["half_life", "s", "q", "w", "mu_T", "mu_150"]
    rows = []
    for k in keys:
        counts = np.bincount(R[k] // 20, minlength=10)                 # 200 ranks -> 10 bins of 20
        rows.append(dict(quantity=k, chi2_p=chisquare(counts).pvalue, share_bottom_5pct=(R[k] < 10).mean(),
                         share_top_5pct=(R[k] >= 190).mean(), mean_rank=R[k].mean() / L, counts=" ".join(map(str, counts))))
    S = pd.DataFrame(rows)
    S.to_csv(paths.EXT_T / "sbc_summary.csv", index=False)
    print(S.round(3).to_string(index=False))
    fig, ax = P.axes(len(keys), w=2.6, h=2.6)
    for a, k in zip(ax, keys):
        a.hist(R[k], bins=np.arange(0, 201, 20), color="0.6", edgecolor="k")
        a.axhline(N / 10, color="r", lw=1)
        a.set(title=k, xlabel="rank of the truth", yticks=[])
    P.save(fig, paths.EXT_F / "sbc.png")
