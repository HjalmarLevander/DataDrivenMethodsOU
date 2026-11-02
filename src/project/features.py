"""Direction-specific posterior gates and independently running control policies."""

import hashlib
import numpy as np
from .models import m_star


def posterior_gate(price, centre_draws, s_draws, c, side, p0, u0):
    m = m_star(s_draws, c)
    beyond = price <= centre_draws - m if side > 0 else price >= centre_draws + m
    return beyond.mean() >= p0 and m.std() / m.mean() <= u0


def gate_stats(post, S, c):
    m = m_star(post["s"], c)
    buy, sell = np.mean(S <= post["mu"] - m), np.mean(S >= post["mu"] + m)
    ess = min(float(post.get("ess", len(m))), len(m))
    se = lambda p: float(np.sqrt(p * (1 - p) / ess)) if ess > 0 else float("inf")
    return {
        "p_sell": float(sell),
        "p_buy": float(buy),
        "U": float(np.std(m) / np.mean(m)),
        "converged": bool(post["converged"]),
        "p_buy_mcse_approx": se(buy),
        "p_sell_mcse_approx": se(sell),
    }


def mle_policy(f, month, anchor, S, cfg, mle):
    mu, s, _, _ = mle
    return abs(S - mu) >= float(m_star(s, cfg.cost)), -int(np.sign(S - mu)), {}


def z2_policy(f, month, anchor, S, cfg, mle):
    mu, _, _, sd = mle
    return abs(S - mu) >= 2 * sd, -int(np.sign(S - mu)), {}


def plugin_policy(f, month, anchor, S, cfg, mle):
    p = f.mcmc(month, anchor)
    mu, m = float(np.median(p["mu"])), float(np.median(m_star(p["s"], cfg.cost)))
    return p["converged"] and abs(S - mu) >= m, -int(np.sign(S - mu)), {}


def filter_policy(p0, u0):
    def policy(f, month, anchor, S, cfg, mle):
        enter, q, _ = mle_policy(f, month, anchor, S, cfg, mle)
        if not enter:
            return False, q, {}
        g = gate_stats(f.mcmc(month, anchor), S, cfg.cost)
        side = "buy" if q > 0 else "sell"
        p, mcse = g["p_" + side], g["p_" + side + "_mcse_approx"]
        return (
            g["converged"] and g["U"] <= u0 and p >= p0,
            q,
            {
                "p": p,
                "U": g["U"],
                "converged": g["converged"],
                "p_mcse_approx": mcse,
                "near_probability_cutoff": abs(p - p0) <= 2 * mcse,
            },
        )

    return policy


def participation_policy(probability, seed):
    """Hash thinning uses only candidate identity/date; it is reproducible across policies."""
    if not 0 <= probability <= 1:
        raise ValueError("Participation probability must be in [0,1]")

    def policy(f, month, anchor, S, cfg, mle):
        enter, q, _ = mle_policy(f, month, anchor, S, cfg, mle)
        date = getattr(f, "decision_date", anchor)
        key = f"{seed}|{getattr(f, 'kind', 'synthetic')}|{month}|{date}|{q}"
        u = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big") / 2**64
        return enter and u < probability, q, {"participation_probability": probability}

    return policy


def volatility_policy(cap):
    """MLE candidates with recent/window daily-move volatility ratio below a fixed cap."""

    def policy(f, month, anchor, S, cfg, mle):
        enter, q, _ = mle_policy(f, month, anchor, S, cfg, mle)
        ratio = f.vol_ratio(month, getattr(f, "decision_date", anchor), anchor)
        return enter and np.isfinite(ratio) and ratio <= cap, q, {"volatility_ratio": ratio}

    return policy


POLICIES = {"z2": z2_policy, "mle": mle_policy, "plugin": plugin_policy}
