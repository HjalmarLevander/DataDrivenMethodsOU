"""Diversified calendar-spread book: confirmatory test on 2006-10..2009-12, plus the 2010-17 cost check (pre-registered, DECISIONS 2026-10-25).
Usage: python calendar_book.py"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import futures_sweep as fs
from ouspread.data.pull import REPO_ROOT

CALS = [k for k in fs.SPREADS if k.endswith("calendar")]


def one(nm, start, end, seed, nsur):
    try:
        s = fs.Spread(fs.SPREADS[nm], start, end)
    except Exception:
        return None
    if len(s.i) < 200:
        return None
    d = s.stats(); rng = np.random.default_rng(seed); sym = fs.SPREADS[nm][0][0]
    P = fs.leg(sym)[0]; P = P[(P.index >= start) & (P.index <= end)].values; df = np.abs(np.diff(P, axis=0)); df = np.round(df[np.isfinite(df) & (df > 0)], 9)
    tick = np.quantile(df, 0.02) if len(df) else np.nan                                  # smallest frequent settlement increment
    R = s.i[:, None] + np.arange(-fs.W + 1, 1); X = sum(w * A[R, c[:, None]] for (_, w, _, _), A, c in zip(s.legs, s.F, s.cols))
    sd = np.nanmedian(np.nanstd(X, 1))
    return dict(spread=nm, b20=d["b20"], null=[s.stats(s.flipped(rng))["b20"] for _ in range(nsur)], tick=tick, sd=sd)


if __name__ == "__main__":
    import calendar_book as cb
    L = []; say = lambda s: (print(s), L.append(s))
    pre = [r for r in Parallel(n_jobs=-1)(delayed(cb.one)(nm, "2006-10-01", "2009-12-31", 700 + k, fs.NSUR) for k, nm in enumerate(CALS)) if r and np.isfinite(r["b20"])]
    b = np.array([r["b20"] for r in pre]); N = np.array([r["null"] for r in pre]); N = N[:, np.isfinite(N).all(0)]
    z = (b.mean() - N.mean()) / N.mean(0).std()
    say(f"Confirmatory, 2006-10..2009-12: {len(b)} calendar spreads with a defined slope; mean b20 {b.mean():+.3f}, martingale null mean {N.mean():+.3f} "
        f"(sd of the surrogate mean {N.mean(0).std():.3f}); z {z:+.2f}; {np.sum(b < 0)} of {len(b)} negative. VERDICT: {'CONFIRMED' if z <= -2 else 'NOT confirmed'}")
    dev = [r for r in Parallel(n_jobs=-1)(delayed(cb.one)(nm, "2010-01-01", "2017-12-31", 900 + k, 0) for k, nm in enumerate(CALS)) if r and np.isfinite(r["b20"])]
    T = pd.DataFrame([{k: r[k] for k in ("spread", "b20", "tick", "sd")} for r in dev]); T["giveback"] = -T.b20 * T.sd; T["cost"] = 4 * T.tick
    T["ratio"] = T.giveback / T.cost
    say(f"Cost check, 2010-17: 20-session give-back of a 1-sd deviation vs 2 ticks per leg per round trip; median ratio {T.ratio.median():+.2f}, "
        f"{np.sum(T.ratio > 1)} of {len(T)} spreads above 1")
    say(T.sort_values("ratio").round(4).to_string(index=False))
    (REPO_ROOT / "results" / "20261025_sweep" / "calendar_book.txt").write_text("\n".join(L) + "\n")
