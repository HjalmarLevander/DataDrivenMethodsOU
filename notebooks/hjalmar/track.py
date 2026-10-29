"""Tracking test: PF vs rolling windows vs Kalman, on known truth.

Metric that matters: % error in m*(s_hat), since that is what reaches the rule.
"""
import numpy as np
from ouspread.core.bertram import m_star
from ouspread.models.registry import create
from ouspread.simulate import scenarios

C, WARM, REPS = 0.003, 400, 8
SCEN = ["constant", "kappa_break", "vol_jump", "vol_drift", "observation_noise"]


def roll(y, W, est):
    out = np.full((len(y), 2), np.nan)
    for t in range(W, len(y), 10):
        w = y[t-W:t]
        p = est.fit(w - w.mean(), np.random.default_rng(0))
        out[t:t+10] = (np.mean(p.kappa), np.mean(p.s))
    return out


def pf_track(y, rng):
    pf = create("pf", n_draws=200)
    pf._s0 = float(np.std(y[:252])); pf.reset(rng)
    out = np.full((len(y), 2), np.nan)
    for t in range(1, len(y)):
        p = pf.step(float(y[t]), float(y[t-1]))
        out[t] = (np.mean(p.kappa), np.mean(p.s))
    return out


print(f"{'scenario':20s} {'method':14s} {'|log s err|':>12s} {'m* %err':>9s}")
for sc in SCEN:
    acc = {}
    for r in range(REPS):
        rng = np.random.default_rng(100 + r)
        path = scenarios.get(sc)(1500, rng)
        est = {"pf": pf_track(path.y, rng),
               "roll 252": roll(path.y, 252, create("mle")),
               "roll 126": roll(path.y, 126, create("mle")),
               "kalman 252": roll(path.y, 252, create("kalman"))}
        sl = slice(WARM, None)
        for k, e in est.items():
            s_hat, s_true = e[sl, 1], path.s[sl]
            m_h, m_t = m_star(s_hat, C), m_star(s_true, C)
            acc.setdefault(k, []).append((
                np.nanmean(np.abs(np.log(s_hat) - np.log(s_true))),
                np.nanmean(np.abs(m_h - m_t) / m_t) * 100))
    for k, v in acc.items():
        m = np.mean(v, 0)
        print(f"{sc:20s} {k:14s} {m[0]:12.3f} {m[1]:8.1f}%")
    print()
