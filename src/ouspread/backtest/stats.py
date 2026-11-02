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
    g1 = (r1**2).mean()
    g2 = (r2**2).mean()
    s1 = np.sqrt(g1 - mu1**2)
    s2 = np.sqrt(g2 - mu2**2)
    diff = mu1 / s1 - mu2 / s2

    # Gradient of (mu1/s1 - mu2/s2) wrt (mu1, mu2, g1, g2).
    grad = np.array(
        [
            g1 / s1**3,
            -g2 / s2**3,
            -0.5 * mu1 / s1**3,
            0.5 * mu2 / s2**3,
        ]
    )

    v = np.column_stack([r1, r2, r1**2, r2**2])
    v = v - v.mean(0)
    lag = int(np.floor(4 * (n / 100.0) ** (2.0 / 9.0)))
    omega = v.T @ v / n
    for l in range(1, lag + 1):
        g = v[l:].T @ v[:-l] / n
        omega += (1.0 - l / (lag + 1.0)) * (g + g.T)

    se = float(np.sqrt(grad @ omega @ grad / n))
    z = diff / se if se > 0 else float("nan")
    return {
        "sharpe_1": float(mu1 / s1),
        "sharpe_2": float(mu2 / s2),
        "diff": float(diff),
        "se": se,
        "z": float(z),
        "p_value": float(2.0 * (1.0 - stats.norm.cdf(abs(z)))) if se > 0 else float("nan"),
        "n": n,
        "hac_lag": lag,
    }


def block_bootstrap_sharpe_diff(r1, r2, block=20, n_boot=5000, rng=None):
    """Compatibility helper: paired moving blocks, annualized Sharpe units.

    For a shared-CL portfolio use project.evaluation.synchronized_bootstrap with
    both spread columns. This 1-D wrapper cannot reconstruct that dependence.
    """
    import pandas as pd
    from project.evaluation import synchronized_bootstrap

    a, b = np.asarray(r1, float), np.asarray(r2, float)
    if a.ndim != 1 or a.shape != b.shape:
        raise ValueError("Aligned 1-D arrays required")
    rng = rng or np.random.default_rng(0)
    result = synchronized_bootstrap(
        pd.DataFrame({"spread": a}),
        pd.DataFrame({"spread": b}),
        block,
        n_boot,
        int(rng.integers(2**31)),
    ).iloc[0]
    return {
        "diff": result.annualized_sharpe_difference,
        "ci_low": result.sharpe_ci_low,
        "ci_high": result.sharpe_ci_high,
        "block": block,
        "n_boot": n_boot,
        "annualization": 252,
        "p_value": np.nan,
    }
