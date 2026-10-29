"""Gate ladder: does the per-trade mean hold as the gate loosens and trades accumulate?  Development 2006-10..2017-12 (pre-registered, DECISIONS 2026-10-24)."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ouspread.backtest.proposal import Config, Fits, filter_policy, run
from ouspread.data.pull import REPO_ROOT

cfg, PER = Config(), ("2006-10-01", "2017-12-31"); OUT = REPO_ROOT / "results" / "20261024_kalman_centre"
LADDER = [("L1  p0 0.8, U<=0.4 (the band)", 0.8, 0.4), ("L2  p0 0.7, U<=0.5", 0.7, 0.5), ("L3  p0 0.7, no U cap", 0.7, 1e9), ("L4  p0 0.5, no U cap", 0.5, 1e9)]
COL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]; ink, muted, grid = "#0b0b0b", "#52514e", "#e6e5e0"
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
for ax, (kind, name) in zip(axes, (("G", "gasoline"), ("D", "distillate"))):
    f = Fits(kind, cfg); f.precompute(*PER); print(f"\n=== {name}, 2006-10..2017-12 ===")
    for (lab, p0, u0), c in zip(LADDER, COL):
        pnl, tr = run(f, filter_policy(p0, u0), cfg, *PER); n = len(tr); m, sd = tr.net.mean(), tr.net.std(ddof=1); se = sd / np.sqrt(n)
        sh = np.sqrt(252) * pnl.mean() / pnl.std(ddof=1)
        print(f"  {lab:32s} {n:3d} trades | mean {m:+.2f} $/bbl per trade (se {se:.2f}, t {m / se:+.1f}) | win {np.mean(tr.net > 0):.0%} | total {tr.net.sum():+.0f} | Sharpe {sh:+.2f} | per-trade sd {sd:.2f} | "
              f"trades for t=2 at this mean: {(2 * sd / abs(m)) ** 2:.0f}" + ("" if m > 0 else " (mean not positive)"))
        ax.plot(np.arange(1, n + 1), tr.net.expanding().mean().values, color=c, lw=2, label=f"{lab} ({n})", zorder=3)
    ax.axhline(0, color=ink, lw=1); ax.set_title(f"{name} crack", loc="left", color=ink, fontsize=10); ax.set_xlabel("trade number (chronological)", color=muted, fontsize=9)
    ax.grid(color=grid, lw=0.6); [s.set_visible(False) for s in (ax.spines["top"], ax.spines["right"])]; ax.tick_params(colors=muted, labelsize=8); ax.legend(frameon=False, fontsize=8, loc="upper right")
axes[0].set_ylabel("running mean net per trade, $/bbl", color=muted, fontsize=9); axes[0].set_ylim(-1.5, 3)
fig.tight_layout(); fig.savefig(OUT / "gate_ladder.png", dpi=150)
