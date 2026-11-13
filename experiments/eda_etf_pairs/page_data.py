"""Collects every number the explainer page shows from out/*.csv into one JSON blob (no hand-copied figures).
Usage: ../../.venv/bin/python page_data.py > out/page_data.json"""
import json

import numpy as np
import pandas as pd

S = pd.read_csv("out/slope_null.csv").assign(excess=lambda d: d.oos_slope5 - d.null_slope5)
per = S.groupby("pair", sort=False).agg(tier=("tier", "first"), slope=("oos_slope5", "mean"), null=("null_slope5", "mean"),
                                        excess=("excess", "mean"), t=("excess", lambda v: v.mean() / v.std() * np.sqrt(len(v))))
slope_tiers = [dict(tier=t, measured=g.slope.median(), null=g.null.median(), passed=int((g.t < -2).sum()), pairs=len(g))
               for t, g in per.groupby("tier")]

V = pd.read_csv("out/vr_by_horizon.csv", index_col=0)
ks = [2, 5, 10, 20, 60]
sim = np.random.default_rng(0).standard_normal((2000, 252)).cumsum(1)
vr = dict(k=ks, A=V.loc["A"].tolist(), B=V.loc["B"].tolist(), C=V.loc["C"].tolist(),
          null=[float(np.median([np.var(s[k:] - s[:-k]) / (k * np.var(np.diff(s))) for s in sim])) for k in ks])

J = pd.read_csv("out/jumps.csv", parse_dates=["date"])
jumps = [dict(tier=t, cause="one-day jump" if j else "gradual drift", events=len(g), back10=g.back10.mean(),
              se10=g.back10.std() / np.sqrt(len(g))) for (t, j), g in J.groupby(["tier", "jump"])]

P = pd.read_csv("out/pair_years.csv")
Jg = J[~J.jump].merge(P[["pair", "year", "form_w"]], on=["pair", "year"])
Y = Jg.groupby(["tier", "pair", "year"]).agg(back20=("back20", "mean"), form_w=("form_w", "first")).reset_index()
weff = []
for t in ("B", "C"):
    g = Y[Y.tier == t]
    low = g.form_w <= g.form_w.median()
    a, b = g[low].back20, g[~low].back20
    weff.append(dict(tier=t, low=a.mean(), high=b.mean(), n_low=len(a), n_high=len(b),
                     t=(a.mean() - b.mean()) / np.sqrt(a.var() / len(a) + b.var() / len(b))))

Q = pd.read_csv("out/quintiles_w_BC.csv")
quint = dict(label=Q.w_quintile.tolist(), w=Q.w.tolist(), z60=Q.z60_net_sd.tolist(), bertram=Q.bertram_net_sd.tolist(),
             z60_pos=Q.z60_positive.tolist(), bertram_pos=Q.bertram_positive.tolist(), n=Q.n.tolist())

R = pd.read_csv("out/reversal.csv")
r1 = R[R.lookback == 1].iloc[0]
rev = dict(terciles=["Low VIX", "Mid VIX", "High VIX"], pct=[r1["net_pct_low VIX"], r1["net_pct_mid VIX"], r1["net_pct_high VIX"]],
           sharpe=[r1["net_sharpe_low VIX"], r1["net_sharpe_mid VIX"], r1["net_sharpe_high VIX"]], gross=r1.gross_pct_per_year,
           net=r1.net_pct_per_year, net_sharpe=r1.net_sharpe)
gate = pd.read_csv("out/reversal_vix_gate.csv").to_dict("records")
E = pd.read_csv("out/events_by_vix.csv").rename(columns={"Unnamed: 1": "group"})
vixrec = E[E.group.isin(["VIX < 15", "15-20", "20-30", "> 30"]) & E.tier.isin(["B", "C"])][["tier", "group", "events", "back10", "se10"]].to_dict("records")

A = pd.read_csv("out/adaptive_beta.csv")
adapt = dict(windows=[20, 60, 120, 250, 504], pairs=list(dict.fromkeys(A.pair)),
             hl={p: g.sort_values("window").ar1_half_life.round(1).tolist() for p, g in A.groupby("pair")},
             sharpe={p: g.sort_values("window").net_sharpe.round(2).tolist() for p, g in A.groupby("pair")},
             cost={p: g.sort_values("window").cost_over_sd.round(3).tolist() for p, g in A.groupby("pair")})

B = pd.read_csv("out/by_pair.csv").merge(per[["t", "excess"]].reset_index(), on="pair")
pairs = B[["pair", "tier", "years", "form_w", "form_mcmc_hl", "cost_over_sd", "excess", "t", "z60_sharpe", "bertram_sharpe",
           "z60_trades_per_year"]].round(3).to_dict("records")

print(json.dumps(dict(slope_tiers=slope_tiers, vr=vr, jumps=jumps, weff=weff, quint=quint, rev=rev, gate=gate, vixrec=vixrec,
                      adapt=adapt, pairs=pairs, n_pair_years=len(P)), default=float))
