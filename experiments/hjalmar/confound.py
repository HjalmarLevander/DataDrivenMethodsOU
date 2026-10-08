"""Is the PF's win on constant-parameter data real, or just more data?

The PF accumulates all history; a 252-day rolling window throws it away. Compare
against an EXPANDING window, which has the same information set.
"""
import numpy as np
from ouspread.core.bertram import m_star
from ouspread.models.registry import create
from ouspread.simulate import scenarios

C, WARM, N, REPS = 0.003, 400, 1500, 5


def expand(y, est):          # same information set as the PF
    out = np.full((len(y), 2), np.nan)
    for t in range(252, len(y), 10):
        w = y[:t]
        p = est.fit(w - w.mean(), np.random.default_rng(0))
        out[t:t+10] = (np.mean(p.kappa), np.mean(p.s))
    return out


def roll(y, W, est):
    out = np.full((len(y), 2), np.nan)
    for t in range(W, len(y), 10):
        w = y[t-W:t]
        p = est.fit(w - w.mean(), np.random.default_rng(0))
        out[t:t+10] = (np.mean(p.kappa), np.mean(p.s))
    return out


def pf_track(y, rng, **kw):
    pf = create("pf", n_draws=200, **kw)
    pf._s0 = float(np.std(y[:252])); pf.reset(rng)
    out = np.full((len(y), 2), np.nan)
    for t in range(1, len(y)):
        p = pf.step(float(y[t]), float(y[t-1]))
        out[t] = (np.mean(p.kappa), np.mean(p.s))
    return out


for sc in ["constant", "kappa_break", "vol_jump"]:
    acc = {}
    for r in range(REPS):
        rng = np.random.default_rng(100 + r)
        path = scenarios.get(sc)(N, rng)
        ms = {"pf": pf_track(path.y, rng),
              "pf slow (sig/4)": pf_track(path.y, rng, sig_a=0.005, sig_b=0.004),
              "expanding": expand(path.y, create("mle")),
              "roll 252": roll(path.y, 252, create("mle"))}
        sl = slice(WARM, None)
        for k, e in ms.items():
            m_h, m_t = m_star(e[sl, 1], C), m_star(path.s[sl], C)
            acc.setdefault(k, []).append(np.nanmean(np.abs(m_h - m_t) / m_t) * 100)
    print(sc)
    for k, v in acc.items():
        print(f"   {k:18s} m* err {np.mean(v):5.1f}%  (se {np.std(v)/np.sqrt(REPS):.1f})")
