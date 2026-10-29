"""Confirmatory test of gasoline - distillate on 2006-10..2009-12, the screen's only candidate (pre-registered, DECISIONS 2026-10-24).
Usage: python confirm_rbho.py"""
import numpy as np
import pandas as pd

from ceiling_screen import NSUR, Panel
from ouspread.data.pull import REPO_ROOT

L, NM = [], "gasoline - distillate"
say = lambda s: (print(s), L.append(s))
for h in (20, 5):
    p = Panel(NM, "2006-10-01", "2009-12-31", h); d = p.stats(p.A0); nul = pd.DataFrame([p.stats(p.flipped()) for _ in range(NSUR)])
    z = lambda k: (d[k] - nul[k].mean()) / nul[k].std()
    say(f"2006-10..2009-12, h = {h}: {len(p.j)} days; trailing slope {d['b_trail']:+.3f} (z {z('b_trail'):+.1f}); excess R2_B {d['R2_B'] - nul.R2_B.mean():+.3f} (z {z('R2_B'):+.1f}); "
        f"per year " + " ".join(f"{k[2:]}:{v:+.2f}" for k, v in d.items() if k.startswith("b_2")))
    if h == 20:
        ok = d["b_trail"] < 0 and z("b_trail") <= -2 and d["R2_B"] - nul.R2_B.mean() > 0
    else:
        ok = ok and d["b_trail"] < 0
q = Panel(NM, h=20); b = q.stats(q.A0); yrs = sorted(k for k in b if k.startswith("b_2"))
X = {}
say("2010-17 diagnostics, h = 20: per-year trailing slope " + " ".join(f"{k[2:]}:{b[k]:+.2f}" for k in yrs))
loo = []
for yr in np.unique(q.year):
    m = q.year != yr; r = Panel.__new__(Panel); r.__dict__ = {**q.__dict__, "j": q.j[m], "i": q.i[m], "year": q.year[m]}; loo.append(r.stats(r.A0)["b_trail"])
say(f"leave-one-year-out trailing slope: max (least negative) {max(loo):+.3f}, min {min(loo):+.3f}")
say(f"VERDICT: {'CONFIRMED (goes to a new pre-registration for the machinery)' if ok else 'NOT confirmed: gasoline - distillate dropped'}")
(REPO_ROOT / "results" / "20261024_ceiling_screen" / "confirm_rbho.txt").write_text("\n".join(L) + "\n")
