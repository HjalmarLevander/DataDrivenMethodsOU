"""Why do decay and learn-while-holding fail?  Mechanism diagnostics, not new specifications (DECISIONS 2026-10-21).

For each spread and period (dev 2010-2017, pre 2006-10..2009-12), reference vs each variant:
  gate inputs   at the baseline's signal dates: median posterior sd(mu)/s0, median p, median U, share passing (p >= 0.8, U <= 0.4)
  vol scale     the "vol" variant's rescaling of s: median and 90% range, and in the highest-volatility year
  trades        for the band cell (p0 0.8, U <= 0.4) and the baseline: count, median holding, exit mix, mean gross of winners and
                losers, and for "update" how far the centre moved during the trade (in s0)
"""
import numpy as np
import pandas as pd
from ouspread.backtest.proposal import POLICIES, Config, Fits, filter_policy, gate_stats, run

PERIODS = {"dev": ("2010-01-01", "2017-12-31"), "pre": ("2006-10-01", "2009-12-31")}
VARIANTS = {"reference": {}, "all-126": dict(decay=126, decay_mode="all"), "vol-63": dict(decay=63, decay_mode="vol"), "exits-update": dict(exits="update")}


def gate_inputs(f, cfg, start, end):
    _, b = run(f, POLICIES["mle"], cfg, start, end)
    rows = []
    for _, t in b.iterrows():
        p = f.mcmc(t.M, t.anchor); g = gate_stats(p, t.S_signal, cfg.cost)
        rows.append((np.std(p["mu"]) / t.s0_e, g["p_buy"] if t.q > 0 else g["p_sell"], g["U"], g["converged"], f.vol_scale(t.M, t.anchor)))
    a = np.array(rows, float)
    return {"sd(mu)/s0": np.median(a[:, 0]), "p": np.median(a[:, 1]), "U": np.median(a[:, 2]),
            "passes 0.8/0.4": np.mean((a[:, 1] >= 0.8) & (a[:, 2] <= 0.4) & (a[:, 3] > 0)),
            "vol scale median [5-95%]": f"{np.median(a[:, 4]):.2f} [{np.quantile(a[:, 4], .05):.2f}, {np.quantile(a[:, 4], .95):.2f}]"}


def trades(f, cfg, pol, start, end):
    _, tr = run(f, pol, cfg, start, end)
    if not len(tr):
        return {"trades": 0}
    win = tr.net > 0
    out = {"trades": len(tr), "held": tr.held.median(), "profit/stop/timeout": "/".join(f"{(tr.exit_reason == r).mean():.0%}" for r in ("profit", "stop", "timeout")),
           "mean win": tr.net[win].mean(), "mean loss": tr.net[~win].mean(), "win rate": win.mean(), "mean net": tr.net.mean()}
    if cfg.exits == "update":                                       # how far the centre had moved by the exit, in s0 at entry
        out["centre moved (s0)"] = np.median([abs(f.mle(t.M, t.exit_signal)[0] - f.mle(t.M, t.anchor)[0]) / f.mle(t.M, t.anchor)[1] for _, t in tr.iterrows()])
    return out


pd.set_option("display.width", 230)
for kind in ("D", "G"):
    for per, (s, e) in PERIODS.items():
        gi, tb, tf = {}, {}, {}
        for v, kw in VARIANTS.items():
            cfg = Config(**kw); f = Fits(kind, cfg); f.precompute(s, e)
            gi[v] = gate_inputs(f, cfg, s, e); tb[v] = trades(f, cfg, POLICIES["mle"], s, e); tf[v] = trades(f, cfg, filter_policy(0.8, 0.4), s, e)
        name = "distillate" if kind == "D" else "gasoline"
        print(f"\n===== {name}, {per} =====\ngate inputs at the baseline's signals:\n" + pd.DataFrame(gi).T.to_string(float_format=lambda x: f"{x:.2f}"))
        print("baseline trades:\n" + pd.DataFrame(tb).T.to_string(float_format=lambda x: f"{x:+.2f}"))
        print("band cell (p0 0.8, U <= 0.4) trades:\n" + pd.DataFrame(tf).T.to_string(float_format=lambda x: f"{x:+.2f}"))
