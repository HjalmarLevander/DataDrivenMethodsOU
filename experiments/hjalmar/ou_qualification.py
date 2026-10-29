"""Does the crack margin revert, and does the futures curve already price that?  Expiry data, 2006-2017 (validation/test untouched).

Spot proxy: each delivery month's LAST settlement before expiry, S_M (the futures price has converged to the prompt margin).
Test 2 -- does the margin revert?  Monthly AR(1) on S_M minus its month-of-year mean (seasonality removed in-sample):
          S_{M+1} - m = phi (S_M - m) + e;  half-life in months; phi < 1 = reversion.
Test 3 -- does the curve forecast it?  Fama (1984) regression at horizon k months, on each contract's expiry date t:
          S_{M+k} - S_M = a + b (F_t(M+k) - S_M) + e
          F_t(M+k) is the same day's price of the contract expiring k months later. b ~ 1: the curve forecasts the change, reversion
          included, so a futures holder earns nothing from it; b < 1: the curve over-reacts (reversion under-priced, tradable);
          b > 1: under-reacts. Non-overlapping observations (every k-th month) so standard errors are honest.
"""
import numpy as np
import pandas as pd
from ouspread.data.pull import pair_panel

for kind, name in (("G", "gasoline"), ("D", "distillate")):
    p = pair_panel(kind); p = p[(p.date >= "2006-01-01") & (p.date <= "2017-12-31")]
    last = p.loc[p.groupby("M").date.idxmax()].set_index("M")              # expiry settlement and date per delivery month
    last = last[last.left <= 3]                                            # must actually reach expiry inside the sample
    S = last.level.sort_index(); S = S[S.index.to_timestamp().year.isin(range(2006, 2018))]
    mo = S.index.month; dev = S - S.groupby(mo).transform("mean")
    a, b = dev.values[:-1], dev.values[1:]; phi = (a @ b) / (a @ a)
    r = b - phi * a; se = np.sqrt(r.var() / (a @ a))
    print(f"\n{name}: {len(S)} monthly expiry settlements | Test 2: monthly AR(1) on deseasonalised margin phi = {phi:.2f} (se {se:.2f}) "
          f"-> half-life {np.log(0.5) / np.log(phi):.1f} months; random walk would be phi = 1")
    P = p.set_index(["date", "M"]).level
    for k in (1, 2, 3, 6):
        rows = []
        for i, (M, t) in enumerate(zip(S.index, last.loc[S.index].date)):
            if i % k or (M + k) not in S.index: continue
            fk = P.get((t, M + k), np.nan)
            if np.isfinite(fk): rows.append((S[M + k] - S[M], fk - S[M]))
        y, x = np.array(rows).T; X = np.c_[np.ones_like(x), x]; beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        e = y - X @ beta; cov = np.linalg.inv(X.T @ X) * e.var(ddof=2); se_b = np.sqrt(cov[1, 1])
        print(f"   Test 3, k = {k} month(s): b = {beta[1]:.2f} (se {se_b:.2f}), t(b = 1) = {(beta[1] - 1) / se_b:+.2f}, n = {len(y)}, "
              f"R^2 = {1 - e.var() / y.var():.2f}")
