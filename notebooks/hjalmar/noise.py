"""What does observation noise actually break -- kappa, or s?

m* depends on s alone. If noise destroys kappa but leaves s intact, then the
Elliott/Kalman machinery fixes a parameter the entry threshold never uses.
"""
import numpy as np
from ouspread.core.ou import simulate_ou, kappa_from_half_life as khl
from ouspread.models.registry import create

HL, S, REPS = 20.0, 0.02, 12
print(f"{'window':>7} {'noise':>6} | {'MLE hl':>7} {'KF hl':>7} | {'MLE s':>7} {'KF s':>7} | {'KF D/s':>7}")
for W in [252, 1000]:
    for nf in [0.0, 0.5, 1.0]:
        acc = []
        for r in range(REPS):
            rng = np.random.default_rng(r)
            x = simulate_ou(W, khl(HL), S, rng)
            y = x + rng.normal(0, nf * S, W)
            y = y - y.mean()
            m = create("mle").fit(y, rng)
            kf = create("kalman"); p = kf.fit(y, rng)
            acc.append((np.log(2)/m.kappa[0], np.log(2)/p.kappa[0],
                        m.s[0], p.s[0], kf.diagnostics()["noise_ratio"]))
        a = np.median(acc, 0)
        print(f"{W:7d} {nf:6.1f} | {a[0]:7.1f} {a[1]:7.1f} | {a[2]:7.4f} {a[3]:7.4f} | {a[4]:7.2f}")
print(f"\ntruth: half-life {HL}, s {S}")
