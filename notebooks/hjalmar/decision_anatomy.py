"""Decision anatomy: when the crack is stretched, what did the time-aware model say, and was it right?  2006-10..2017 (no validation).

Every eligible day (the proposal's contract), the stretch z = (S - mu) / sd from the proposal's own-history MLE (the z = 2 rule's
measure); a stretch EPISODE is a run of days with |z| >= 2, same sign, same contract; its TRIGGER is the first day.
At each trigger, in the stretch's reversal direction q = -sign(z), the Schwartz posterior gives P(q E > c) over
  the 20-session hold   -> p20      and   the contract's whole remaining life (left - lag - buffer)  -> p_life
and classifies the trigger:
  agree      p20 >= 0.8                        the model would take the reversal now
  no: time   p20 < 0.8 <= p_life               an edge only if held longer than the hold
  no: edge   p_life < 0.8, P(-q E > c) < 0.8   no edge in the reversal direction at any horizon
  opposite   P(-q E > c) >= 0.8 at 20          the model wants the other side
Outcomes, from the fill at t+1, in direction q, net of c = $0.05:  R20 (20-session hold), R_life (held to the delivery buffer);
half-way reversion = the contract closes at least half the fill's distance to mu, and how many sessions it took (censored at
the delivery buffer); too early = sessions from trigger to the episode's most stretched day, and the adverse move before it
(in window sd). Usage: python decision_anatomy.py OUT_DIR
"""
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ouspread.backtest.proposal import Config, Fits
from ouspread.data.pull import REPO_ROOT, calendar
from ouspread.models import schwartz as sw

cfg, YEAR, P0, C, NEVER = Config(), 252.0, 0.8, Config().cost, 300
CAL = calendar(); POS = pd.Series(np.arange(len(CAL)), CAL)
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "."); OUT.mkdir(parents=True, exist_ok=True)


def days_table(kind):
    f = Fits(kind, cfg); post = pickle.loads((REPO_ROOT / "data" / "cache" / f"schwartz_{kind}_w252_v2.pkl").read_bytes())
    anchors = np.array(sorted(post)); rows = []
    for t, M in f.candidate[(f.candidate.index >= "2006-10-01") & (f.candidate.index <= "2017-12-31")].items():
        a = anchors[anchors <= t]
        if not len(a) or "error" in post[a[-1]] or not post[a[-1]]["converged"]:
            continue
        ser = f.series[M]; S = ser.level[t]; lt = int(ser.left[t]); mu, _, _, sd = f.mle(M, f.anchor[t])
        z = (S - mu) / sd; q = -int(np.sign(z)); pa = post[a[-1]]
        h20, hl = min(cfg.hold, lt - cfg.lag - cfg.buffer), lt - cfg.lag - cfg.buffer
        E20 = sw.expected_change(pa, lt / YEAR, cfg.lag / YEAR, h20 / YEAR); EL = sw.expected_change(pa, lt / YEAR, cfg.lag / YEAR, hl / YEAR)
        path = ser.level[ser.index > t].values[:hl + 1]                     # fill at path[0], exit at path[h]
        if len(path) <= h20:
            continue
        x0 = path[0]; move = q * (path - x0); dist = abs(x0 - mu)
        hit = np.nonzero(move >= 0.5 * dist)[0]
        rows.append(dict(date=t, M=M, z=z, q=q, sd=sd, p20=np.mean(q * E20 > C), p_life=np.mean(q * EL > C), p_opp=np.mean(-q * E20 > C),
                         R20=move[h20] - C, R_life=move[-1] - C, half_at=hit[0] if len(hit) else np.nan, life=len(path) - 1))
    d = pd.DataFrame(rows)
    d["episode"] = ((d.z.abs() < 2) | (np.sign(d.z) != np.sign(d.z.shift())) | (d.M != d.M.shift())).cumsum()
    return d


def classify(r):
    if r.p20 >= P0:
        return "agree"
    if r.p_opp >= P0:
        return "opposite"
    return "no: time" if r.p_life >= P0 else "no: edge"


def episodes(d):
    s = d[d.z.abs() >= 2]; out = []
    for _, g in s.groupby("episode"):
        g = g.sort_values("date"); t0 = g.iloc[0]; pk = g.z.abs().values.argmax()
        out.append({**t0.to_dict(), "len": len(g), "to_peak": pk, "extra_stretch": abs(g.z.values[pk]) - abs(t0.z)})
    e = pd.DataFrame(out); e["cls"] = e.apply(classify, axis=1); return e


def table(e):
    g = e.groupby("cls")
    t = pd.DataFrame({"triggers": g.size(), "R20 mean": g.R20.mean(), "R20 win": g.R20.apply(lambda x: (x > 0).mean()),
                      "half-way in 20": g.half_at.apply(lambda x: (x <= 20).mean()), "half-way ever": g.half_at.apply(lambda x: x.notna().mean()),
                      "median sessions to half-way": g.half_at.median(), "R_life mean": g.R_life.mean(), "R_life win": g.R_life.apply(lambda x: (x > 0).mean()),
                      "triggered before peak": g.to_peak.apply(lambda x: (x > 0).mean()), "extra stretch after trigger (sd)": g.extra_stretch.median()})
    allr = pd.DataFrame({"triggers": [len(e)], "R20 mean": [e.R20.mean()], "R20 win": [(e.R20 > 0).mean()], "half-way in 20": [(e.half_at <= 20).mean()],
                         "half-way ever": [e.half_at.notna().mean()], "median sessions to half-way": [e.half_at.median()], "R_life mean": [e.R_life.mean()],
                         "R_life win": [(e.R_life > 0).mean()], "triggered before peak": [(e.to_peak > 0).mean()],
                         "extra stretch after trigger (sd)": [e.extra_stretch.median()]}, index=["ALL z>=2 triggers"])
    return pd.concat([t, allr])


pd.set_option("display.width", 260)
ink, muted, grid = "#0b0b0b", "#52514e", "#e6e5e0"
COL = {"agree": "#2a78d6", "no: time": "#eb6834", "no: edge": "#1baf7a", "opposite": "#eda100"}   # validated, fixed order
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
for ax, (kind, name) in zip(axes, (("G", "gasoline"), ("D", "distillate"))):
    d = days_table(kind); e = episodes(d); d.to_parquet(OUT / f"days_{kind}.parquet"); e.to_csv(OUT / f"triggers_{kind}.csv", index=False)
    print(f"\n=== {name}: {len(d)} eligible days, {len(e)} stretch triggers (|z| >= 2), 2006-10..2017 ===")
    print(table(e).round(2).to_string())
    print("by period:", "; ".join(f"{p}: {len(x)} triggers, R20 {x.R20.mean():+.2f}, half-way in 20 {(x.half_at <= 20).mean():.0%}"
                                    for p, x in (("2006-09", e[e.date < "2010"]), ("2010-17", e[e.date >= "2010"]))))
    lose, win = e[e.R20 <= 0], e[e.R20 > 0]
    print(f"losers vs winners at 20: never half-reverted before delivery {lose.half_at.isna().mean():.0%} vs {win.half_at.isna().mean():.0%}; "
          f"half-reverted only AFTER the hold {(lose.half_at > 20).mean():.0%} vs {(win.half_at > 20).mean():.0%}; "
          f"median extra stretch after trigger {lose.extra_stretch.median():.2f} vs {win.extra_stretch.median():.2f} sd; "
          f"losers that would have won if held to delivery {(lose.R_life > 0).mean():.0%}")
    rev = e[e.half_at.notna()]
    print(f"of triggers that half-reverted at all ({len(rev)}): within the 20-session hold {(rev.half_at <= 20).mean():.0%}, after it {(rev.half_at > 20).mean():.0%}")
    print("per year (triggers, mean R20):", " ".join(f"{y % 100:02d}:{len(x)},{x.R20.mean():+.1f}" for y, x in e.groupby(e.date.dt.year)))
    y = e.half_at.clip(lower=1).fillna(NEVER) * np.exp(np.random.default_rng(0).uniform(-0.12, 0.12, len(e)) * e.half_at.isna())  # never: own band
    for cls, g in e.assign(y=y).groupby("cls"):
        ax.scatter(g.date, g.y, s=26, color=COL[cls], label=f"{cls} ({len(g)})", edgecolor="white", linewidth=0.6, zorder=3)
    ax.axhline(20, color=ink, lw=1.2, ls="--"); ax.text(e.date.min(), 21, "20-session hold", color=ink, fontsize=8, va="bottom")
    ax.axhspan(NEVER * 0.8, NEVER * 1.25, color=grid, zorder=0); ax.set_yscale("log"); ax.set_ylim(0.8, NEVER * 1.4)
    ax.set_yticks([1, 2, 5, 10, 20, 50, 100, NEVER], ["≤1", "2", "5", "10", "20", "50", "100", "never"]); ax.minorticks_off()
    ax.set_title(f"{name} crack: sessions until the stretch half-reverted", loc="left", color=ink, fontsize=10)
    ax.grid(color=grid, lw=0.6); [s.set_visible(False) for s in (ax.spines["top"], ax.spines["right"])]
    ax.tick_params(colors=muted, labelsize=8)
axes[0].set_ylabel("sessions from fill until half-reverted (log)", color=muted, fontsize=8)
for ax in axes:
    ax.legend(frameon=False, fontsize=8, title="time-aware model at the trigger", title_fontsize=8, loc="upper right", bbox_to_anchor=(1, 0.86), ncol=4, columnspacing=1, handletextpad=0.2)
fig.tight_layout(); fig.savefig(OUT / "half_reversion.png", dpi=150)
