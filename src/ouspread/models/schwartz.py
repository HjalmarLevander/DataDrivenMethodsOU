"""Schwartz (1997) one-factor model on a futures curve, with delivery-month seasonals, fitted by Kalman filter and MCMC.

Spot factor (USD/bbl):  dX = kappa (mu_P - X) dt + sigma dW            (real world, P)
Futures:                F_t(T) = g[month T] + mu_Q + e^{-kappa tau} (X_t - mu_Q) + eps,   eps ~ N(0, sigma_e^2)
mu_Q is where the curve expects the spread to settle, mu_P where it actually tends; g sums to zero over the 12 months.
Expected change of a contract between tau-a and tau-a-h (years to delivery), whatever X is:
    E_P[F_{t+a+h} - F_{t+a}] = (mu_P - mu_Q) (e^{-kappa (tau-a-h)} - e^{-kappa (tau-a)})

The linear parameters beta = (mu_P, mu_Q, g_0..g_10) enter the filter affinely, so for fixed theta = (log half-life,
log sigma, log sigma_e) the likelihood is Gaussian in beta (de Jong 1991): run the filter on the data and the design columns
together, then beta | theta ~ N(S_EE^-1 S_Ee, S_EE^-1) under a flat prior, and the marginal likelihood of theta is closed form.
MCMC walks only theta (3-d); beta is drawn exactly. Time unit: years, 252 sessions.
"""
from __future__ import annotations

import numpy as np
from numba import njit

K = 13                                       # mu_P, mu_Q, 11 free seasonals (g_11 = -sum)
LOG2, YEAR = np.log(2.0), 252.0
HL_BOUNDS = (np.log(1.0), np.log(2000.0))   # half-life in sessions


@njit(cache=True)
def _suff(kappa, sigma, sig_e, y, tau, mon, start, dt):
    """Sum of log|F|, n, and S_ee, S_Ee, S_EE over the window (sessions start[j]:start[j+1] of the flat arrays)."""
    A, B, P = 0.0, np.zeros(K), sigma ** 2 / (2 * kappa)
    B[0] = 1.0                                                     # X_0 ~ N(mu_P, sigma^2 / 2 kappa)
    See, SEe, SEE, logdet, n = 0.0, np.zeros(K), np.zeros((K, K)), 0.0, 0
    s2 = sig_e ** 2
    for j in range(len(start) - 1):
        if j > 0:
            phi = np.exp(-kappa * dt[j]); A *= phi; B *= phi; B[0] += 1 - phi
            P = phi ** 2 * P + sigma ** 2 * (1 - phi ** 2) / (2 * kappa)
        lo, hi = start[j], start[j + 1]
        m = hi - lo
        if m == 0:
            continue
        b = np.exp(-kappa * tau[lo:hi]); e = y[lo:hi] - b * A
        E = np.zeros((m, K))
        for i in range(m):
            E[i, 1] = 1 - b[i]
            if mon[lo + i] < 11:
                E[i, 2 + mon[lo + i]] = 1.0
            else:
                E[i, 2:] = -1.0
            E[i] += b[i] * B
        bb = b @ b; c = P / (s2 + P * bb)
        Fe = (e - c * b * (b @ e)) / s2                            # F^-1 e,  F = s2 I + P b b'
        FE = (E - c * np.outer(b, b @ E)) / s2                     # F^-1 E
        See += e @ Fe; SEe += E.T @ Fe; SEE += E.T @ FE
        logdet += m * np.log(s2) + np.log(1 + P * bb / s2); n += m
        g = P * (1 - c * bb) / s2                                  # Kalman gain = g * b
        A += g * (b @ e); B -= g * (b @ E); P -= P ** 2 * (bb - c * bb ** 2) / s2
    return logdet, n, See, SEe, SEE


def unpack(theta):
    hl, sigma, sig_e = np.exp(theta)
    return LOG2 / (hl / YEAR), sigma, sig_e


BETA_SD = 100.0                              # vague N(0, 100^2) prior on beta (USD/bbl): keeps a month absent from a window proper


def marginal(theta, data):
    """log p(data | theta) with beta integrated out, and beta's conditional mean and precision."""
    if not HL_BOUNDS[0] <= theta[0] <= HL_BOUNDS[1]:
        return -np.inf, None, None
    logdet, n, See, SEe, SEE = _suff(*unpack(theta), *data)
    lam = BETA_SD ** -2; prec = SEE + lam * np.eye(K)
    try:
        L = np.linalg.cholesky(prec)
    except np.linalg.LinAlgError:
        return -np.inf, None, None
    bhat = np.linalg.solve(prec, SEe)
    ll = -0.5 * (logdet + See - SEe @ bhat + 2 * np.log(np.diag(L)).sum() - K * np.log(lam) + n * np.log(2 * np.pi))
    return ll, bhat, prec


def pack(y, tau, mon, session):
    """Flat arrays for _suff from per-observation y, tau (years), delivery month 0..11, and session index (sorted, 0-based)."""
    n_s = int(session.max()) + 1
    start = np.searchsorted(session, np.arange(n_s + 1)).astype(np.int64)
    dt = np.full(n_s, 1 / YEAR)
    return (np.asarray(y, float), np.asarray(tau, float), np.asarray(mon, np.int64), start, dt)


def fit(data, rng, n_chains=4, warmup=1500, iters=2500, n_draws=1000):
    """MH on theta with beta drawn exactly. Returns draws of kappa (per year), sigma, sigma_e, premium mu_P - mu_Q, mu_P, mu_Q,
    and diagnostics. Starts from the MLE; proposal covariance from the warm-up."""
    from scipy.optimize import minimize
    from .mcmc.diagnostics import ess_bulk, rhat
    def nll(th):
        ll = marginal(th, data)[0]
        return -ll if np.isfinite(ll) else 1e12
    best = min((minimize(nll, np.array([np.log(h), np.log(5.0), np.log(0.3)]), method="Nelder-Mead",
                         options={"xatol": 1e-4, "fatol": 1e-4, "maxiter": 2000}) for h in (20, 100, 500)), key=lambda r: r.fun)
    chains = []
    for c in range(n_chains):
        th = best.x + rng.normal(0, 0.05, 3); lp = -nll(th); cov, scale, out = np.diag([0.05, 0.02, 0.02]) ** 2, 1.0, []
        for i in range(warmup + iters):
            prop = th + rng.multivariate_normal(np.zeros(3), scale * cov); lq = -nll(prop)
            acc = np.log(rng.uniform()) < lq - lp
            if acc:
                th, lp = prop, lq
            if i < warmup:
                scale *= np.exp((acc - 0.3) / np.sqrt(i + 1))               # Robbins-Monro toward 30% acceptance
                if i > 200 and i % 100 == 0:
                    cov = np.cov(np.array(out[-200:]).T) + 1e-8 * np.eye(3)
                out.append(th.copy())
            else:
                out.append(th.copy())
        chains.append(np.array(out[warmup:]))
    ch = np.stack(chains)                                                 # chains x iters x 3
    rh = max(rhat(ch[..., j]) for j in range(3)); es = min(ess_bulk(ch[..., j]) for j in range(3))
    flat = ch.reshape(-1, 3)[rng.choice(n_chains * iters, n_draws, replace=False)]
    kap, sig, se, prem, muP, muQ = (np.empty(n_draws) for _ in range(6))
    for i, th in enumerate(flat):
        _, bhat, SEE = marginal(th, data); beta = rng.multivariate_normal(bhat, np.linalg.inv(SEE))
        kap[i], sig[i], se[i] = unpack(th); muP[i], muQ[i] = beta[0], beta[1]; prem[i] = beta[0] - beta[1]
    return dict(kappa=kap, sigma=sig, sigma_e=se, premium=prem, mu_P=muP, mu_Q=muQ, rhat=float(rh), ess=float(es),
                converged=bool(rh < 1.01 and es > 400), mle=best.x)


def expected_change(post, tau, a, h):
    """Draws of E_P[F_{t+a+h} - F_{t+a}] for a contract tau years from delivery at t (a, h in years)."""
    k = post["kappa"]
    return post["premium"] * (np.exp(-k * (tau - a - h)) - np.exp(-k * (tau - a)))
