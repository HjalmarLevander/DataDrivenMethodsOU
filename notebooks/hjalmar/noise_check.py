"""Pre-registered diagnostic (DECISIONS 2026-10-21): is there observation noise in the crack settlements for denoising to remove?

1. Lag-1 autocorrelation of daily within-contract changes of the held contract (2010-2017). Additive observation noise makes it
   negative (-1/2 for pure noise); a sign-flip null gives its sampling spread.
2. The noise-aware grid posterior's mean D/s (noise sd over latent stationary sd) on 60 evenly spaced real windows, beside the
   same statistic on simulated OU windows with half-life 35 days and noise 0% and 50% of s: what "no noise" looks like for it.
"""
import numpy as np
from ouspread.core.ou import kappa_from_half_life, simulate_ou
from ouspread.models.kalman.grid import KalmanGrid
from reversion import W, Setup

rng = np.random.default_rng(4)


def lag1(st, A):
    d = []
    for j in np.unique(st.j):
        L = A[st.rows[j], j]; q = st.i[st.j == j]; lo, hi = q.min(), q.max() + 1
        x = np.diff(L[lo - 1:hi]); d.append((x[:-1], x[1:]))
    a, b = np.concatenate([u for u, _ in d]), np.concatenate([v for _, v in d])
    return float(np.corrcoef(a, b)[0, 1])


def noise_ratio(y):
    e = KalmanGrid(n_draws=400); e.fit(y - y.mean(), np.random.default_rng(0)); return e.diagnostics()["noise_ratio"]


for name in ("gasoline crack", "distillate crack"):
    st = Setup(name); r = lag1(st, st.A0)
    nul = np.array([lag1(st, st.flipped(rng.choice([-1.0, 1.0], st.A0.shape[0]))) for _ in range(200)])
    k = np.linspace(0, st.n - 1, 60).astype(int)
    real = np.array([noise_ratio(st.A0[st.rows[st.j[q]][st.i[q] - W:st.i[q]], st.j[q]]) for q in k])
    print(f"{name}: lag-1 autocorrelation of daily changes {r:+.3f} (null {nul.mean():+.3f} +- {nul.std():.3f}, z {(r - nul.mean()) / nul.std():+.1f}); "
          f"posterior D/s on real windows median {np.median(real):.2f} [{np.quantile(real, .1):.2f}, {np.quantile(real, .9):.2f}]")
kp = kappa_from_half_life(35)
for f in (0.0, 0.5):
    sim = [noise_ratio(simulate_ou(W, kp, 1.0, rng) + f * rng.normal(0, 1, W)) for _ in range(60)]
    print(f"reference, simulated OU half-life 35d with noise {f:.0%} of s: posterior D/s median {np.median(sim):.2f} [{np.quantile(sim, .1):.2f}, {np.quantile(sim, .9):.2f}]")
