"""All numbers for the executive summary page, recomputed with the final spec and the fixed (profile) MLE.
Writes results/20261021_exec_summary/data.json. Development years 2010-2017 plus the pre-sample check 2006-10..2009-12."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ouspread.backtest.proposal import POLICIES, Config, Fits, filter_policy, gate_stats, run
from ouspread.core.bertram import m_star

OUT = Path("results/20261021_exec_summary"); OUT.mkdir(parents=True, exist_ok=True)
cfg, P0 = Config(), (0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
sh = lambda p: float(np.sqrt(252) * p.mean() / p.std()) if p.std() > 0 else None
r2 = lambda x: None if x is None or not np.isfinite(x) else round(float(x), 2)
data = {}
for kind in ("D", "G"):
    f = Fits(kind, cfg); f.precompute("2006-10-01", "2017-12-31")
    d = {}
    # 1. what the model sees, 2014-2015: spread, entry band, posterior 5-95% range of each boundary, entries
    rows = []
    for t in f.candidate["2014-01-01":"2015-12-31"].index:
        M, at = f.candidate[t], f.anchor[t]; S = f.series[M].level.get(t, np.nan); mu, s, k, _ = f.mle(M, at)
        m0 = float(m_star(s, cfg.cost)); p = f.mcmc(M, at); m = m_star(p["s"], cfg.cost)
        rows.append([str(t.date()), str(M), r2(S), r2(mu - m0), r2(mu + m0), r2(np.quantile(p["mu"] - m, .05)), r2(np.quantile(p["mu"] - m, .95)),
                     r2(np.quantile(p["mu"] + m, .05)), r2(np.quantile(p["mu"] + m, .95))])
    _, b = run(f, POLICIES["mle"], cfg, "2014-01-01", "2015-12-31", record_gate=True)
    d["anatomy"] = {"rows": rows, "entries": [[str(pd.Timestamp(t.fill).date()), r2(t.entry), bool(t.converged and t.p >= 0.8 and t.U <= 0.4), r2(t.p)] for t in b.itertuples()]}
    # 2. why the baseline loses: promised vs realised reversion, exit mix, win rate (2010-2017)
    why = {}
    for lab, pol in (("baseline", POLICIES["mle"]), ("gate p0 0.8, U<=0.4", filter_policy(0.8, 0.4))):
        _, tr = run(f, pol, cfg)
        k = np.array([f.mle(M, a)[2] for M, a in zip(tr.M, tr.anchor)])
        why[lab] = {"promised": r2(np.median(1 - np.exp(-k * tr.held))), "realised": r2(np.median(1 - (tr.exit - tr.mu_e) / (tr.entry - tr.mu_e))),
                    "exits": {r: r2((tr.exit_reason == r).mean()) for r in ("profit", "stop", "timeout")}, "win": r2((tr.net > 0).mean()), "trades": len(tr)}
    d["why"] = why
    # 3. Sharpe by gate strictness (2010-2017), no U cap and U <= 0.4
    d["sweep"] = {}
    for u0 in (1e9, 0.4):
        pts = []
        for p0 in P0:
            pol = POLICIES["mle"] if (p0 == 0 and u0 > 9) else filter_policy(p0, u0)
            pnl, tr = run(f, pol, cfg); pts.append([p0, r2(sh(pnl)), len(tr)])
        d["sweep"]["none" if u0 > 9 else "0.4"] = pts
    # 4. per-year net P&L, baseline vs the band cell, 2006-2017
    years = {}
    for lab, pol in (("baseline", POLICIES["mle"]), ("band", filter_policy(0.8, 0.4))):
        pnl = pd.concat([run(f, pol, cfg, "2006-10-01", "2009-12-31")[0], run(f, pol, cfg, "2010-01-01", "2017-12-31")[0]])
        years[lab] = {int(y): r2(v) for y, v in pnl.groupby(pnl.index.year).sum().items()}
        years[lab + "_sharpe"] = {"dev": r2(sh(pnl["2010":"2017"])), "pre": r2(sh(pnl[:"2009"]))}
    d["years"] = years
    f.save(); data[kind] = d; print(kind, "done", flush=True)
(OUT / "data.json").write_text(json.dumps(data))
print(json.dumps({k: {"why": v["why"], "years": v["years"]} for k, v in data.items()}, indent=1)[:3000])
