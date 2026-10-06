"""Inference on performance differences.

Two Sharpe ratios computed on the same period are not independent, and the
difference between them has a wide sampling distribution. Eyeballing "0.62 vs
0.48" and calling it an improvement is the mistake this module exists to
prevent. Use `ledoit_wolf_sharpe_test` for every headline comparison in the
paper.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

__all__ = ["ledoit_wolf_sharpe_test", "block_bootstrap_sharpe_diff"]


def ledoit_wolf_sharpe_test(r1: np.ndarray, r2: np.ndarray) -> dict:
    """HAC-robust test for equality of two Sharpe ratios on the same sample.

    Ledoit & Wolf (2008), "Robust performance hypothesis testing with the Sharpe
    ratio". This implements the asymptotic (delta-method + Newey-West) version,
    not the studentised bootstrap in the paper -- adequate for a first pass, but
    prefer `block_bootstrap_sharpe_diff` for the final numbers, since the
    asymptotic version is known to be liberal in small samples.
    """
    r1 = np.asarray(r1, float)
    r2 = np.asarray(r2, float)
    if r1.shape != r2.shape:
        raise ValueError("return series must be the same length")
    n = r1.size

    mu1, mu2 = r1.mean(), r2.mean()
    g1 = (r1 ** 2).mean()
    g2 = (r2 ** 2).mean()
    s1 = np.sqrt(g1 - mu1 ** 2)
    s2 = np.sqrt(g2 - mu2 ** 2)
    diff = mu1 / s1 - mu2 / s2

    # Gradient of (mu1/s1 - mu2/s2) wrt (mu1, mu2, g1, g2).
    grad = np.array([
        g1 / s1 ** 3, -g2 / s2 ** 3,
        -0.5 * mu1 / s1 ** 3, 0.5 * mu2 / s2 ** 3,
    ])

    v = np.column_stack([r1, r2, r1 ** 2, r2 ** 2])
    v = v - v.mean(0)
    lag = int(np.floor(4 * (n / 100.0) ** (2.0 / 9.0)))
    omega = v.T @ v / n
    for l in range(1, lag + 1):
        g = v[l:].T @ v[:-l] / n
        omega += (1.0 - l / (lag + 1.0)) * (g + g.T)

    se = float(np.sqrt(grad @ omega @ grad / n))
    z = diff / se if se > 0 else float("nan")
    return {
        "sharpe_1": float(mu1 / s1), "sharpe_2": float(mu2 / s2),
        "diff": float(diff), "se": se, "z": float(z),
        "p_value": float(2.0 * (1.0 - stats.norm.cdf(abs(z)))) if se > 0 else float("nan"),
        "n": n, "hac_lag": lag,
    }


def block_bootstrap_sharpe_diff(r1: np.ndarray, r2: np.ndarray,
                                block: int = 21, n_boot: int = 5000,
                                rng: np.random.Generator | None = None) -> dict:
    """Circular block bootstrap CI for the Sharpe difference.

    Blocks preserve the autocorrelation that a paired t-test would ignore.
    Default block of 21 days is one trading month; for strategies that hold
    positions longer, raise it to at least the median trade duration.
    """
    rng = rng or np.random.default_rng(0)
    r1, r2 = np.asarray(r1, float), np.asarray(r2, float)
    n = r1.size
    n_blocks = int(np.ceil(n / block))

    def _sr(x):
        sd = x.std(ddof=1)
        return x.mean() / sd if sd > 0 else np.nan

    obs = _sr(r1) - _sr(r2)
    boot = np.empty(n_boot)
    for b in range(n_boot):
        starts = rng.integers(0, n, n_blocks)
        idx = np.concatenate([(np.arange(s, s + block) % n) for s in starts])[:n]
        boot[b] = _sr(r1[idx]) - _sr(r2[idx])

    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    return {
        "diff": float(obs), "ci_low": float(lo), "ci_high": float(hi),
        "p_value": float(np.mean(np.sign(boot) != np.sign(obs)) * 2),
        "block": block, "n_boot": n_boot,
    }
