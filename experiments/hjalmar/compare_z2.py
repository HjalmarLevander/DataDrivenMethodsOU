"""The gated rule (p0 0.8, U <= 0.4; centre uncertain) against the z >= 2 rule, trade by trade. Development years 2010-2017.

Both run independently with the same eligibility, exits and costs. Two trades on the same spread "coincide" when their holding
periods overlap. Groups: both, z-only (split into won = profit we missed / lost = loss we avoided), gate-only (won / lost).
For a z-only trade: what the gate saw at z's signal (direction probability p, U, converged). For a gate-only trade: its z-score
|S - mu| / window sd at entry. Writes results/20261021_compare_z2/trades.csv and prints the summary and notable examples.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from ouspread.backtest.proposal import POLICIES, Config, Fits, filter_policy, gate_stats, run

OUT = Path("results/20261021_compare_z2"); OUT.mkdir(parents=True, exist_ok=True); cfg = Config()
rows = []
for kind, name in (("D", "distillate"), ("G", "gasoline")):
    f = Fits(kind, cfg)
    _, z = run(f, POLICIES["z2"], cfg); _, g = run(f, filter_policy(0.8, 0.4), cfg)
    ov = lambda a, B: B[(B.fill <= a.exit_fill) & (B.exit_fill >= a.fill)]
    for rule, A, B in (("z2", z, g), ("gate", g, z)):
        for _, t in A.iterrows():
            o = ov(t, B); mu, s, k, sd = f.mle(t.M, t.anchor); post = f.mcmc(t.M, t.anchor); gs = gate_stats(post, t.S_signal, cfg.cost)
            rows.append(dict(spread=name, rule=rule, M=str(t.M), signal=t.signal.date(), fill=t.fill.date(), exit=t.exit_fill.date(), q=int(t.q),
                             entry=round(t.entry, 2), exit_reason=t.exit_reason, net=round(t.net, 2), both=len(o) > 0,
                             same_direction=bool(len(o) and (o.q == t.q).all()), zscore=round(abs(t.S_signal - mu) / sd, 2),
                             p=round(gs["p_buy"] if t.q > 0 else gs["p_sell"], 2), U=round(gs["U"], 2), converged=gs["converged"]))
df = pd.DataFrame(rows); df.to_csv(OUT / "trades.csv", index=False)
df["group"] = np.where(df.both, "both entered", np.where(df.rule == "z2", np.where(df.net > 0, "z=2 only, won (we missed it)", "z=2 only, lost (we avoided it)"),
                                                          np.where(df.net > 0, "gate only, won", "gate only, lost")))
pd.set_option("display.width", 220)
for name, d in df.groupby("spread", sort=False):
    print(f"\n===== {name} crack, 2010-2017 =====")
    s = d.groupby(["rule", "group"]).agg(trades=("net", "size"), total_net=("net", "sum"), mean_net=("net", "mean"), median_p=("p", "median"),
                                         median_U=("U", "median"), median_z=("zscore", "median")).round(2)
    print(s.to_string())
    both = d[d.both]
    print(f"both entered: {both[both.rule == 'z2'].shape[0]} z=2 trades overlap a gate trade, same direction in "
          f"{both.same_direction.mean():.0%}; net on those: z=2 {both[both.rule == 'z2'].net.sum():+.2f}, gate {both[both.rule == 'gate'].net.sum():+.2f}")
    for grp, n in (("z=2 only, won (we missed it)", 4), ("z=2 only, lost (we avoided it)", 4), ("gate only, won", 4), ("gate only, lost", 3)):
        e = d[d.group == grp].sort_values("net", key=abs, ascending=False).head(n)
        if len(e):
            print(f"  {grp}, largest:\n" + e[["M", "signal", "exit", "q", "entry", "exit_reason", "net", "zscore", "p", "U"]].to_string(index=False))
