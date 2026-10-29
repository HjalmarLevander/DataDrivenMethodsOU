"""Hindsight study on the training years 2010-2017 (pre-registered, DECISIONS 2026-10-24).  Usage: python hindsight.py"""
import numpy as np
import pandas as pd

from ouspread.backtest.proposal import Config, Fits
from ouspread.data.pull import REPO_ROOT, calendar

cfg, CAL, C = Config(), calendar(), Config().cost; POS = pd.Series(np.arange(len(CAL)), CAL)
BAND = {"G": {"z=2": -12.7, "gate band": -20.4}, "D": {"z=2": -19.3, "gate band": +35.7}}      # 2010-17 totals, results/20261021_gate_sweep/band_check.txt


def ols(x, y):
    X = np.c_[np.ones_like(x), x]; b = np.linalg.lstsq(X, y, rcond=None)[0]; e = y - X @ b; return b[1], 1 - e.var() / y.var()


for kind, name in (("G", "gasoline"), ("D", "distillate")):
    f = Fits(kind, cfg); el = f.candidate[(f.candidate.index >= "2010-01-01") & (f.candidate.index <= "2017-12-31")]
    rows, gains = [], {}
    for t, M in el.items():
        j = POS[t]; s = f.series[M]; lv = s.level; left = int(s.left[t]); H = min(cfg.hold, left - cfg.lag - cfg.buffer)
        if H < 1:
            continue
        a = lv.get(CAL[j + 1], np.nan); path = np.array([lv.get(CAL[j + 1 + h], np.nan) for h in range(1, H + 1)])
        if not np.isfinite(a) or not np.isfinite(path).all():
            continue
        mu, _, k, sd = f.mle(M, f.anchor[t]); X = lv[t]; far = CAL[min(j + 22, len(CAL) - 1)]
        rows.append(dict(date=t, j=j, M=M, X=X, h=H, y=path[-1] - a, sd=sd, kappa=k, mle=mu, A=lv.mean(), B=lv[(lv.index <= t) | (lv.index > far)].mean()))
        gains[j] = np.abs(path - a)
    D = pd.DataFrame(rows); print(f"\n{'=' * 8} {name}: {len(D)} eligible sessions 2010-17 {'=' * 8}")
    # ---- (1) movement and the perfect-foresight bound
    ay = D.y.abs(); print(f"(1) |{cfg.hold}-session change| median {ay.median():.2f} $/bbl = {ay.median() / C:.0f}x the round-trip cost; {np.mean(ay > C):.0%} of sessions exceed the cost; "
                         f"median {np.median(ay / D.sd):.2f} window sds")
    n = len(CAL) + 40; V, ch = np.zeros(n), np.zeros(n, int)
    for j in range(n - 40, -1, -1):
        V[j], best = V[j + 1], 0
        if j in gains:
            for h, g in enumerate(gains[j], 1):
                v = g - C + V[j + h + 2]
                if v > V[j]:
                    V[j], best = v, h
        ch[j] = best
    j, trades = int(D.j.min()), []
    while j <= int(D.j.max()):
        if ch[j]:
            h = ch[j]; trades.append((CAL[j + 1 + h].year, gains[j][h - 1] - C)); j += h + 2
        else:
            j += 1
    T = pd.DataFrame(trades, columns=["year", "net"])
    print(f"    perfect foresight (best swing per trade, hold <= {cfg.hold}): {len(T)} trades, mean {T.net.mean():.2f} $/bbl per trade, total {T.net.sum():.0f} $/bbl over 8 years "
          f"({T.net.sum() / 8:.0f}/yr); by year: " + " ".join(f"{y % 100:02d}:{v:.0f}" for y, v in T.groupby('year').net.sum().items()))
    print(f"    realised 2010-17 totals for comparison: z=2 {BAND[kind]['z=2']:+.1f}, gate band {BAND[kind]['gate band']:+.1f} $/bbl")
    # ---- (2) hindsight centres
    print("(2) stretch measured from each centre (z = (X - c)/window sd); first day of each |z| >= 2 episode, reversal trade toward c, 20-session hold:")
    for lab, col in (("proposal MLE centre", "mle"), ("hindsight A: full-life mean", "A"), ("hindsight B: mean excluding the next 21 sessions", "B")):
        z = (D.X - D[col]) / D.sd; big = z.abs() >= 2; new = big & (~big.shift(fill_value=False) | (np.sign(z) != np.sign(z.shift())) | (D.M != D.M.shift()))
        R = -np.sign(z[new]) * D.y[new] - C; b, r2 = ols((D[col] - D.X).values, D.y.values)
        print(f"    {lab:48s} triggers {new.sum():3d}, mean R20 {R.mean():+.2f}, win {np.mean(R > 0):.0%}, total {R.sum():+.0f} | all sessions: y on (c - X) slope {b:+.2f}, R^2 {r2:.3f}")
    # ---- (3) hindsight selection among the proposal-centre triggers
    tg = pd.read_csv(REPO_ROOT / "results" / "20261024_decision_anatomy" / f"triggers_{kind}.csv", parse_dates=["date"]); tg = tg[tg.date >= "2010-01-01"]
    print(f"(3) proposal-centre triggers {len(tg)}: take all {tg.R20.sum():+.0f} $/bbl; with perfect selection (winners only) {tg.R20.clip(lower=0).sum():+.0f}; "
          f"win rate {np.mean(tg.R20 > 0):.0%}, mean winner {tg.R20[tg.R20 > 0].mean():+.2f}, mean loser {tg.R20[tg.R20 <= 0].mean():+.2f}")
