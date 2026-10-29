"""Anatomy of the algorithm's decisions on the crack spreads (development years 2010-2017, the agreed spec).

For every session: the candidate contract, its MLE centre mu, scale s0, half-life, the baseline's entry band mu -+ m0, the
posterior's 5-95% range for the lower and upper boundaries mu -+ m*, the stop distance, whether the baseline would signal,
and whether the gate (p >= p0, U <= u0) agrees. Prints a dollar table per spread and draws one figure per spread for a window
of time with the actual trades from the development run overlaid.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ouspread.backtest.proposal import Config, Fits, gate_stats
from ouspread.core.bertram import m_star

RUN = Path(sys.argv[1]); OUT = Path(sys.argv[2]); ZOOM = ("2014-01-01", "2015-12-31")
INK, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"                          # reference palette slots 1-3
cfg = Config()


def sessions(kind):
    f = Fits(kind, cfg); rows = []
    for t in f.candidate.index[(f.candidate.index >= "2010-01-01") & (f.candidate.index <= "2017-12-31")]:
        M, at = f.candidate[t], f.anchor[t]; S = f.series[M].level.get(t, np.nan)
        mu, s, k, _ = f.mle(M, at); m0 = float(m_star(s, cfg.cost)); d = S - mu; q = -int(np.sign(d))
        row = dict(date=t, M=str(M), S=S, mu=mu, s0=s, m0=m0, hl=np.log(2) / k, signal=abs(d) >= m0 and abs(d) < cfg.stop * s)
        if row["signal"] or (ZOOM[0] <= str(t.date()) <= ZOOM[1]):
            p = f.mcmc(M, at); m = m_star(p["s"], cfg.cost); g = gate_stats(p, S, cfg.cost)
            row |= dict(lo5=np.quantile(p["mu"] - m, .05), lo95=np.quantile(p["mu"] - m, .95), up5=np.quantile(p["mu"] + m, .05),
                        up95=np.quantile(p["mu"] + m, .95), post_hl=float(np.median(np.log(2) / p["kappa"])), U=g["U"],
                        p=g["p_buy"] if q > 0 else g["p_sell"], conv=g["converged"], vr=f.vol_ratio(M, t, at))
        rows.append(row)
    f.save()
    return pd.DataFrame(rows).set_index("date")


def table(d, tr, kind):
    sig = d[d.signal]
    gate = lambda p0, u0: (sig.conv.astype(bool) & (sig.p >= p0) & (sig.U <= u0)).mean()
    t = tr[(tr.spread == kind) & (tr.policy == "mle")]
    return {"crack level $/bbl (median)": d.S.median(), "MLE centre mu (median)": d.mu.median(),
            "stationary scale s0 $/bbl": d.s0.median(), "entry distance m0 $/bbl": d.m0.median(), "m0 / s0": (d.m0 / d.s0).median(),
            "MLE half-life (sessions)": d.hl.median(), "posterior half-life at signals": sig.post_hl.median(),
            "posterior band on the boundary, 5-95% width $/bbl": (sig.up95 - sig.up5).median(),
            "stop distance $/bbl (4 s0 x vol)": (cfg.stop * sig.s0 * np.maximum(1, sig.vr)).median(),
            "sessions with a baseline signal": sig.shape[0] / d.shape[0], "  of which gate passes (0.8, 1.0)": gate(0.8, 1.0),
            "  of which gate passes (0.9, 0.5)": gate(0.9, 0.5), "baseline trades / year": len(t) / 8,
            "  ended at profit / stop / timeout": "/".join(f"{(t.exit_reason == r).mean():.0%}" for r in ("profit", "stop", "timeout"))}


def figure(d, tr, kind, name):
    z = d.loc[ZOOM[0]:ZOOM[1]]; t = tr[(tr.spread == kind) & (tr.policy == "mle")]
    t = t[(pd.to_datetime(t.signal) >= ZOOM[0]) & (pd.to_datetime(t.signal) <= ZOOM[1])]
    fig, ax = plt.subplots(figsize=(11, 4.6), facecolor=SURF); ax.set_facecolor(SURF)
    for M, g in z.groupby("M", sort=False):                                    # one segment per held contract: never join rolls
        x = g.index
        ax.fill_between(x, g.up5, g.up95, color=AQUA, alpha=0.18, lw=0); ax.fill_between(x, g.lo5, g.lo95, color=AQUA, alpha=0.18, lw=0)
        ax.plot(x, g.mu + g.m0, color=ORANGE, lw=1.2); ax.plot(x, g.mu - g.m0, color=ORANGE, lw=1.2)
        ax.plot(x, g.S, color=BLUE, lw=2)
    acc = t.converged.astype(bool) & (t.p >= 0.8)
    for sel, face in ((~acc, SURF), (acc, INK)):
        tt = t[sel]; ax.scatter(pd.to_datetime(tt.fill), tt.entry, s=46, marker="o", facecolor=face, edgecolor=INK, lw=1.4, zorder=5)
    lo, hi = np.nanpercentile(np.r_[z.lo5, z.up95, z.S], [0.5, 99.5]); pad = 0.05 * (hi - lo); ax.set_ylim(lo - pad, hi + pad)
    ax.set_title(f"{name}: held contract and the algorithm's thresholds, 2014-2015", loc="left", color=INK, fontsize=12)
    ax.set_ylabel("$/bbl", color=MUTED); ax.tick_params(colors=MUTED); ax.grid(color=GRID, lw=0.8); [s.set_visible(False) for s in ax.spines.values()]
    h = [plt.Line2D([], [], color=BLUE, lw=2), plt.Line2D([], [], color=ORANGE, lw=1.2), plt.Rectangle((0, 0), 1, 1, color=AQUA, alpha=0.3),
         plt.Line2D([], [], marker="o", ls="", mfc=SURF, mec=INK), plt.Line2D([], [], marker="o", ls="", mfc=INK, mec=INK)]
    ax.legend(h, ["spread (held contract)", "baseline entry band  mu -+ m0", "posterior 5-95% range of each boundary",
                  "baseline entry, gate says no", "baseline entry, gate agrees (p >= 0.8)"], loc="upper center", bbox_to_anchor=(0.5, -0.08),
              frameon=False, fontsize=8.5, ncol=3)
    fig.tight_layout(); fig.savefig(OUT / f"anatomy_{kind}.png", dpi=160, facecolor=SURF); plt.close(fig)


if __name__ == "__main__":
    tr = pd.read_csv(RUN / "trades.csv"); out = {}
    for kind, name in (("G", "Gasoline crack"), ("D", "Distillate crack")):
        d = sessions(kind); d.to_csv(OUT / f"anatomy_{kind}.csv"); out[name] = table(d, tr, kind); figure(d, tr, kind, name)
    df = pd.DataFrame(out); pd.set_option("display.width", 200)
    print(df.to_string(float_format=lambda v: f"{v:.2f}")); df.to_csv(OUT / "anatomy_table.csv")
