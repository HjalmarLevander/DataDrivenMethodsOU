"""How does the strategy perform as the posterior gate gets stricter, and why?  Development years 2010-2017, final spec, c = $0.05.

Grid: p0 (posterior boundary agreement) x u0 (threshold noise-to-signal cap U = sd(m*)/mean(m*)), from no gate to very strict.
Each cell is an independent walk-forward run. Per cell:
  performance   trades, net $/bbl, net per trade, Sharpe, win rate, exits (profit / stop / timeout)
  why           realised reversion: the share of the entry deviation from mu_e that closed by the exit, against what the
                fitted OU promised over the same holding, 1 - e^{-kappa held}; mean entry depth in s0
  fairness      the gate applied to the BASELINE's own trades (matched replay): their mean net against random baseline subsets
                of the same size and entry-depth mix -> percentile (50% = no better than random)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ouspread.backtest.proposal import POLICIES, Config, Fits, filter_policy, replay, run, summarise

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "."); cfg = Config()
P0 = (0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95); U0 = (0.3, 0.4, 0.5, 0.75, 1.0, np.inf)
INK, MUTED, GRID, SURF, BLUE, ORANGE = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb", "#2a78d6", "#eb6834"


def why(tr, fits):
    if not len(tr):
        return {}
    k = np.array([fits.mle(pd.Period(M, "M") if isinstance(M, str) else M, pd.Timestamp(a))[2] for M, a in zip(tr.M, tr.anchor)])
    d0, d1 = tr.entry - tr.mu_e, tr.exit - tr.mu_e
    return {"realised_reversion": float(np.median(1 - d1 / d0)), "promised_reversion": float(np.median(1 - np.exp(-k * tr.held))),
            "entry_depth_s0": float(np.median(np.abs(tr.S_signal - tr.mu_e) / tr.s0_e))}


rows = []
for kind, name in (("G", "gasoline"), ("D", "distillate")):
    fits = Fits(kind, cfg); fits.precompute("2010-01-01", "2017-12-31")
    _, base = run(fits, POLICIES["mle"], cfg, record_gate=True)
    for p0 in P0:
        for u0 in U0:
            pol = POLICIES["mle"] if (p0 == 0 and np.isinf(u0)) else filter_policy(p0, u0 if np.isfinite(u0) else 1e9)
            pnl, tr = run(fits, pol, cfg)
            r = dict(spread=name, p0=p0, u0=u0, **summarise(pnl, tr), net_per_trade=float(tr.net.mean()) if len(tr) else np.nan, **why(tr, fits))
            rep = replay(base, p0, u0 if np.isfinite(u0) else 1e9, n_rand=4000)
            r |= {"replay_accepted": rep["accepted"], "replay_mean_net": rep.get("accepted_mean_net", np.nan),
                  "random_subset_mean_net": rep.get("matched_mean_net", np.nan), "replay_pct_vs_random": rep.get("pct_rank", np.nan)}
            rows.append(r)
    print(f"{name} done", flush=True)
df = pd.DataFrame(rows); df.to_csv(OUT / "gate_sweep.csv", index=False)

pd.set_option("display.width", 250)
cols = ["n_trades", "net_pnl", "net_per_trade", "sharpe", "win_rate", "exit_profit", "exit_stop", "exit_timeout",
        "entry_depth_s0", "realised_reversion", "promised_reversion", "replay_accepted", "replay_mean_net", "random_subset_mean_net", "replay_pct_vs_random"]
for name, g in df.groupby("spread", sort=False):
    print(f"\n{name}: rows = boundary agreement p0, columns as named; u0 = inf means no U cap")
    print(g.set_index(["p0", "u0"])[cols].round(2).to_string())

fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), facecolor=SURF, sharey=True)
for ax, (name, g) in zip(axs, df.groupby("spread", sort=False)):
    g = g[np.isinf(g.u0)].sort_values("p0")                                       # the p0 path with no U cap
    ax.set_facecolor(SURF); ax.axhline(0, color=MUTED, lw=1)
    ax.plot(g.p0, g.net_per_trade, color=BLUE, lw=2, marker="o", ms=7, label="gated strategy (independent run)")
    ax.plot(g.p0, g.random_subset_mean_net, color=ORANGE, lw=2, marker="s", ms=7, label="random baseline trades, same count and depth")
    for _, r in g.iterrows():
        ax.annotate(f"{int(r.n_trades)}", (r.p0, r.net_per_trade), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8, color=MUTED)
    ax.set_title(f"{name} crack", loc="left", color=INK); ax.set_xlabel("gate strictness: required boundary agreement p0", color=MUTED)
    ax.grid(color=GRID); ax.tick_params(colors=MUTED); [s.set_visible(False) for s in ax.spines.values()]
axs[0].set_ylabel("net $/bbl per trade", color=MUTED)
axs[0].legend(loc="upper center", bbox_to_anchor=(1.05, -0.17), ncol=2, frameon=False, fontsize=9)
fig.suptitle("Stricter gate, 2010-2017: per-trade result against random trades (labels = number of trades)", x=0.01, ha="left", color=INK)
fig.tight_layout(); fig.savefig(OUT / "gate_sweep.png", dpi=160, facecolor=SURF)
