"""Would a translation (shape) map have anything to fix on real spreads?  Development years 2010-2017 only.

Shape of the standardised deviation X = (L - trailing 252d mean) / trailing sd at every signal date (reversion.py's
construction), in two halves (2010-13, 2014-17): skewness and excess kurtosis, and the KS distance between the halves.
Reference: the same numbers on sign-flipped surrogates, i.e. what a martingale with the data's own volatility produces
-- a demeaned random-walk window has its own non-Gaussian shape, so 'non-Gaussian' alone means nothing.
"""
import numpy as np
from scipy.stats import kurtosis, ks_2samp, skew
from reversion import SPREADS, Setup

rng = np.random.default_rng(3)


def shape(st, A):
    mu = np.empty(st.n); sd = np.empty(st.n)
    from reversion import roll_stats
    for j in np.unique(st.j):
        q = st.j == j; m, s, _ = roll_stats(A[st.rows[j], j]); mu[q], sd[q] = m[st.i[q]], s[st.i[q]]
    X = (A[st.rt, st.j] - mu) / sd; a, b = X[st.year <= 2013], X[st.year >= 2014]
    return [skew(a), skew(b), kurtosis(a), kurtosis(b), ks_2samp(a, b).statistic]


print(f"{'spread':>17} | {'skew 10-13':>10} {'skew 14-17':>10} {'exkurt 10-13':>12} {'exkurt 14-17':>12} {'KS halves':>9}   (martingale surrogate mean [5%, 95%])")
for name in SPREADS:
    st = Setup(name); d = shape(st, st.A0)
    nul = np.array([shape(st, st.flipped(rng.choice([-1.0, 1.0], st.A0.shape[0]))) for _ in range(200)])
    lo, mid, hi = np.percentile(nul, [5, 50, 95], axis=0)
    print(f"{name:>17} | " + " ".join(f"{v:+7.2f} [{l:+.2f},{h:+.2f}]" for v, l, h in zip(d, lo, hi)))
