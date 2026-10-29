"""Convergence diagnostics the proposal requires: rank-normalised split R-hat and bulk / tail effective sample size.

Following Vehtari, Gelman, Simpson, Carpenter & Buerkner (2021), "Rank-normalization, folding, and localization: an
improved R-hat for assessing convergence of MCMC". `draws` is (chains, iterations) for one quantity.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm, rankdata

__all__ = ["rhat", "ess_bulk", "ess_tail", "summarise"]


def _split(x):
    n = x.shape[1] // 2
    return np.vstack([x[:, :n], x[:, -n:]])


def _z(x):
    """Rank-normalise all draws jointly (Blom offsets)."""
    r = rankdata(x, method="average").reshape(x.shape)
    return norm.ppf((r - 0.375) / (x.size + 0.25))


def _rhat_raw(x):
    m, n = x.shape
    b, w = n * x.mean(1).var(ddof=1), x.var(1, ddof=1).mean()
    return float(np.sqrt(((n - 1) / n * w + b / n) / w)) if w > 0 else np.inf


def rhat(draws):
    """max(bulk, tail) rank-normalised split R-hat. Below 1.01 is the proposal's bar."""
    x = _split(np.asarray(draws, float))
    folded = np.abs(x - np.median(x))
    return max(_rhat_raw(_z(x)), _rhat_raw(_z(folded)))


def _ess_raw(x):
    """Multi-chain ESS with Geyer's initial monotone sequence (the Stan estimator)."""
    m, n = x.shape
    xc = x - x.mean(1, keepdims=True)
    f = np.fft.rfft(xc, 2 * n, axis=1)
    acov = np.fft.irfft(f * np.conj(f), axis=1)[:, :n] / n                   # per-chain autocovariance
    w = x.var(1, ddof=1).mean(); var_plus = (n - 1) / n * w + (n * x.mean(1).var(ddof=1) / n if m > 1 else 0.0)
    if var_plus <= 0:
        return float(m * n)
    rho = 1.0 - (w - acov.mean(0)) / var_plus
    rho[0] = 1.0
    pairs = rho[:-1:2] + rho[1::2]                                            # Geyer: sum adjacent pairs while positive
    k = np.argmax(pairs < 0) if (pairs < 0).any() else len(pairs)
    pairs = np.minimum.accumulate(pairs[:k])                                  # ... and keep them monotone
    tau = -1.0 + 2.0 * pairs.sum()
    return float(m * n / max(tau, 1.0 / np.log10(m * n)))


def ess_bulk(draws):
    return _ess_raw(_z(_split(np.asarray(draws, float))))


def ess_tail(draws):
    """min ESS of the 5% and 95% quantile indicators: how well the tails (where entry cut-offs live) are sampled."""
    x = _split(np.asarray(draws, float)); q5, q95 = np.quantile(x, [0.05, 0.95])
    return min(_ess_raw((x <= q5).astype(float)), _ess_raw((x <= q95).astype(float)))


def summarise(named: dict) -> dict:
    """{name: (chains, iterations)} -> {name: {rhat, ess_bulk, ess_tail}} plus the worst of each."""
    out = {k: {"rhat": rhat(v), "ess_bulk": ess_bulk(v), "ess_tail": ess_tail(v)} for k, v in named.items()}
    out["worst"] = {"rhat": max(d["rhat"] for d in out.values()), "ess_bulk": min(d["ess_bulk"] for d in out.values()),
                    "ess_tail": min(d["ess_tail"] for d in out.values())}
    return out
