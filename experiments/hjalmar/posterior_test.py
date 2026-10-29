"""Does posterior confidence pick out the windows where reversion is real?  The proposal's H2 mechanism, on 2010-2017 data.

For every signal date (held contract, as in reversion.py) the exact grid posterior over (kappa, s) on its 252-day window,
flat in log kappa (half-lives 1.5-2000 days) and log s, conditional AR(1) likelihood, two specifications:
  fixed   centre fixed at the window mean (the original proposal)
  joint   centre integrated out analytically under mu ~ N(window mean, (2 window sd)^2) (the corrected proposal)
Confidence statistics, oriented so higher = more confident the spread reverts:
  P(hl<60)    posterior probability that the half-life is under 60 days
  kappa_q20   posterior 20% quantile of kappa (the gate that did best in simulation)
  kappa_mean  posterior mean of kappa (the same information without the uncertainty)
  -U          minus Std(m*)/Mean(m*), the proposal's noise-to-signal gate, m* at c = $0.05
  -vol        minus the window sd (control)
Test: g = b_top - b_bottom, the reversion slope (as in reversion.py) in the top minus the bottom tercile of the statistic.
g < 0 means windows the posterior trusts really do revert more. Null: identical computation on sign-flipped surrogates,
which also show how often each posterior calls a pure martingale 'confidently mean-reverting' (P(hl<60) > 0.9).
"""
import sys

import numpy as np
import pandas as pd
from reversion import W, Setup, slope
from ouspread.core.bertram import m_star

NSUR, C, HZ = 300, 0.05, (5, 20)
LK = np.linspace(np.log(np.log(2) / 2000), np.log(np.log(2) / 1.5), 60)
LS = np.linspace(-1.2, 1.6, 48)
STATS = ("P(hl<60)", "kappa_q20", "kappa_mean", "-U", "-vol")
rng = np.random.default_rng(11)


def window_sums(st, A):
    """Centred window sums for each signal date: n, Sa, Sb, Saa, Sbb, Sab, window sd, and the deviation X."""
    out = np.empty((st.n, 8))
    for j in np.unique(st.j):
        q = np.flatnonzero(st.j == j); L = A[st.rows[j], j]
        for k in q:
            w = L[st.i[k] - W:st.i[k]]; m, sd = w.mean(), w.std(); a, b = w[:-1] - m, w[1:] - m
            out[k] = (len(a), a.sum(), b.sum(), a @ a, b @ b, a @ b, sd, (L[st.i[k]] - m) / sd)
    return out


def posterior_stats(S, joint):
    n, Sa, Sb, Saa, Sbb, Sab, sd = (S[:, i][:, None, None] for i in range(7))
    phi = np.exp(-np.exp(LK))[None, :, None]; s = sd * np.exp(LS)[None, None, :]
    v = s ** 2 * (1 - phi ** 2)
    Sr, Srr = Sb - phi * Sa, Sbb - 2 * phi * Sab + phi ** 2 * Saa
    if joint:
        a2t2 = (1 - phi) ** 2 * (2 * sd) ** 2
        ll = -0.5 * ((n - 1) * np.log(v) + np.log(v + n * a2t2) + (Srr - a2t2 / (v + n * a2t2) * Sr ** 2) / v)
    else:
        ll = -0.5 * (n * np.log(v) + Srr / v)
    p = np.exp(ll - ll.max(axis=(1, 2), keepdims=True)); p /= p.sum(axis=(1, 2), keepdims=True)
    pk, ps = p.sum(2), p.sum(1)                                            # marginals over kappa and over s
    kap = np.exp(LK); cdf = np.cumsum(pk, 1)
    q20 = kap[np.minimum((cdf < 0.2).sum(1), len(LK) - 1)]
    ms = m_star(S[:, 6:7] * np.exp(LS)[None, :], C)                         # m* on each date's s-grid
    mm = (ps * ms).sum(1); msd = np.sqrt(np.maximum((ps * ms ** 2).sum(1) - mm ** 2, 0))
    return {"P(hl<60)": pk[:, kap > np.log(2) / 60].sum(1), "kappa_q20": q20, "kappa_mean": (pk * kap).sum(1),
            "-U": -msd / mm, "-vol": -S[:, 6]}


def evaluate(st, A):
    S = window_sums(st, A); X = S[:, 7]
    Y = {h: (A[st.rth[h], st.j] - A[st.rt1, st.j]) / S[:, 6] for h in HZ}
    out = {}
    for spec in ("fixed", "joint"):
        P = posterior_stats(S, spec == "joint")
        out[spec, "confident"] = float(np.mean(P["P(hl<60)"] > 0.9))
        out[spec, "share_hl<60"] = float(np.mean(P["P(hl<60)"]))
        for nm in STATS:
            lo, hi = np.quantile(P[nm], [1 / 3, 2 / 3])
            for h in HZ:
                t, b = P[nm] >= hi, P[nm] <= lo
                out[spec, nm, h] = slope(X[t], Y[h][t]) - slope(X[b], Y[h][b])
    return out


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "."
    rows = []
    for name in ("gasoline crack", "distillate crack"):
        st = Setup(name); d = evaluate(st, st.A0)
        nul = [evaluate(st, st.flipped(rng.choice([-1.0, 1.0], st.A0.shape[0]))) for _ in range(NSUR)]
        for spec in ("fixed", "joint"):
            for key in ("confident", "share_hl<60"):
                nv = np.array([x[spec, key] for x in nul])
                rows.append(dict(spread=name, spec=spec, stat=key, h=0, data=d[spec, key], null_mean=nv.mean(), null_sd=nv.std(), z=np.nan))
            for nm in STATS:
                for h in HZ:
                    nv = np.array([x[spec, nm, h] for x in nul])
                    rows.append(dict(spread=name, spec=spec, stat=nm, h=h, data=d[spec, nm, h], null_mean=nv.mean(), null_sd=nv.std(),
                                     z=(d[spec, nm, h] - nv.mean()) / nv.std()))
        print(pd.DataFrame([r for r in rows if r["spread"] == name]).round(4).to_string(index=False), flush=True)
    pd.DataFrame(rows).to_csv(f"{out}/posterior_test.csv", index=False)
