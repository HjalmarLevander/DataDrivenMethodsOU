"""Every moving-centre MCMC posterior fitted in this project, on one scale, so "which assets suit the method" can be answered across
asset classes rather than one study at a time.

Each source contributes the posterior median half-life and permanent share w of a formation-window spread, plus what class of
instrument it was. Reference points from simulation (DECISIONS 2026-11-07): a true OU with a fixed centre gives w ~ 0.03 and
recovers its half-life; a pure random walk gives w ~ 0.64 and a half-life around 270.
Output: out/consolidated.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

S = []


def add(name, kind, df, hl, w, n_label="pair-years"):
    d = df[[hl, w]].dropna()
    d.columns = ["hl", "w"]
    S.append(d.assign(source=name, kind=kind))


B = Path("..")
try:
    add("multi-asset ETF pairs (this screen)", "mixed ETF pairs", pd.read_csv("out/screen.csv"), "hl", "w")
except FileNotFoundError:
    pass
add("S&P 500 same-industry stock pairs", "single stocks", pd.read_csv(B / "selective_pairs/out/crsp_pairs.csv"), "hl", "w")
add("country ETF pairs", "country ETFs", pd.read_csv(B / "selective_pairs/out/etf_pairs.csv"), "hl", "w")
e = pd.read_csv(B / "eda_etf_pairs/out/pair_years.csv")
for tier, label in (("A", "same-index ETF twins"), ("B", "same-class ETF pairs"), ("C", "economically linked pairs")):
    add(label, label, e[e.tier == tier], "form_mcmc_hl", "form_w")
add("stock vs bond spreads", "cross-asset", pd.read_csv(B / "stock_bond/out/B_pair_years.csv"), "hl", "w")
c = pd.read_csv(B / "../results/extension/tables/dev_r2_posteriors.csv")
add("crack-spread futures", "futures", c, "h_median", "w_median")

D = pd.concat(S, ignore_index=True)
D.to_csv("out/consolidated.csv", index=False)
pd.set_option("display.width", 250)
g = D.groupby("source").agg(n=("hl", "size"), hl_p10=("hl", lambda v: v.quantile(.1)), hl_median=("hl", "median"),
                            hl_p90=("hl", lambda v: v.quantile(.9)), share_hl_under_20=("hl", lambda v: (v <= 20).mean()),
                            w_median=("w", "median"), share_w_under_015=("w", lambda v: (v <= .15).mean())).sort_values("w_median")
print("Posterior verdict by instrument type (all MCMC fits in the project, formation windows only)\n")
print(g.round(3).to_string())
print("\nSimulation reference points: a true fixed-centre OU gives w about 0.03; a random walk about 0.64 with a half-life near 270.")
best = g[(g.share_hl_under_20 > 0.2) | (g.w_median < 0.15)]
print("\nTypes where the posterior is at all favourable (short half-life in >20% of fits, or median w below 0.15):")
print("  " + (", ".join(best.index) if len(best) else "none"))
