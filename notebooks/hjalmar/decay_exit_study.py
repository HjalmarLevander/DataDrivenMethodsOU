"""Pre-registered studies A (decay) and B (learn-while-holding exits), DECISIONS 2026-10-21."""
import sys
import numpy as np
import pandas as pd
from ouspread.backtest.proposal import POLICIES, Config, Fits, filter_policy, run

PERIOD = sys.argv[1] if len(sys.argv) > 1 else "dev"
START, END = {"dev": ("2010-01-01", "2017-12-31"), "pre": ("2006-10-01", "2009-12-31")}[PERIOD]
POL = {"baseline": POLICIES["mle"], "p0.8 U0.4": filter_policy(0.8, 0.4), "p0.8 U0.5": filter_policy(0.8, 0.5), "p0.8 none": filter_policy(0.8, 1e9)}
CFGS = {"reference": {}} | {f"all-{h}": dict(decay=h, decay_mode="all") for h in (252, 126, 63)} \
       | {f"vol-{h}": dict(decay=h, decay_mode="vol") for h in (252, 126, 63)} | {"exits-update": dict(exits="update")}
sh = lambda p: float(np.sqrt(252) * p.mean() / p.std()) if p.std() > 0 else np.nan
rows = []
for kind in ("D", "G"):
    for cname, kw in CFGS.items():
        cfg = Config(**kw); f = Fits(kind, cfg); f.precompute(START, END)
        for pname, pol in POL.items():
            pnl, tr = run(f, pol, cfg, START, END); yr = pnl.groupby(pnl.index.year).sum()
            rows.append(dict(spread=kind, config=cname, policy=pname, sharpe=sh(pnl), trades=len(tr), net=pnl.sum(),
                             top_year=yr.max() / max(yr[yr > 0].sum(), 1e-9), loo_min=min(sh(pnl[pnl.index.year != y]) for y in yr.index)))
        f.save(); print(kind, cname, "done", flush=True)
df = pd.DataFrame(rows); df.to_csv(f"results/20261021_decay_exit_{PERIOD}.csv", index=False)
pd.set_option("display.width", 220)
for kind, g in df.groupby("spread"):
    t = g.pivot(index="config", columns="policy", values="sharpe")[list(POL)].reindex(list(CFGS))
    t["band mean"] = t[["p0.8 U0.4", "p0.8 U0.5", "p0.8 none"]].mean(1)
    print(f"\n{'distillate' if kind == 'D' else 'gasoline'} crack, {PERIOD}: Sharpe (trades for the band's U0.4 cell)")
    print(t.round(2).assign(trades=g.pivot(index="config", columns="policy", values="trades")["p0.8 U0.4"].reindex(list(CFGS))).to_string())
    b = g[g.policy != "baseline"].pivot(index="config", columns="policy", values="loo_min").reindex(list(CFGS)).min(1)
    tY = g[g.policy != "baseline"].pivot(index="config", columns="policy", values="top_year").reindex(list(CFGS)).max(1)
    print("band robustness: min leave-one-year-out Sharpe " + ", ".join(f"{c} {v:+.2f}" for c, v in b.items()))
    print("band robustness: max top-year share " + ", ".join(f"{c} {v:.0%}" for c, v in tY.items()))
