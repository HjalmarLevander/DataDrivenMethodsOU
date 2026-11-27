"""EDA 4: conditional mean reversion (liquidity provision).
 (g) do pair deviations that open when the VIX is high come back, when calm-market ones do not? (events from eda2.py)
 (h) the sector reversal of eda3 (d), gated by a FIXED VIX level known in advance (no full-sample terciles)
Output: out/events_by_vix.csv, out/reversal_vix_gate.csv
"""
import numpy as np
import pandas as pd

C = pd.read_csv("data/close.csv", index_col=0, parse_dates=True)
vix = C["^VIX"].ffill()
pd.set_option("display.width", 250)

J = pd.read_csv("out/jumps.csv", parse_dates=["date"])
J["vix"] = vix.reindex(J.date).values
J["regime"] = pd.cut(J.vix, [0, 15, 20, 30, 100], labels=["VIX < 15", "15-20", "20-30", "> 30"])
P = pd.read_csv("out/pair_years.csv")[["pair", "year", "form_w"]]
J = J.merge(P, on=["pair", "year"])
J["w_half"] = np.where(J.form_w <= J.groupby("tier").form_w.transform("median"), "low w", "high w")
agg = dict(events=("back10", "size"), back10=("back10", "mean"), se10=("back10", lambda v: v.std() / np.sqrt(len(v))),
           back20=("back20", "mean"), se20=("back20", lambda v: v.std() / np.sqrt(len(v))))
G = J[~J.jump].groupby(["tier", "regime"], observed=True).agg(**agg)
H = J[~J.jump].groupby(["tier", "w_half"], observed=True).agg(**agg)
pd.concat([G, H]).to_csv("out/events_by_vix.csv")
print("(g) gradual (non-jump) deviations of 1.5 rolling sds: recovery toward the centre in rolling sds, by VIX at the event\n", G.round(3).to_string())
print("\n    ... by formation w (below / above the tier median)\n", H.round(3).to_string())

SEC = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]
R = C[SEC].pct_change(fill_method=None).dropna()
rows = []
for gate in (0, 20, 25, 30):
    prev, out = np.zeros(len(SEC)), []
    for i in range(1, len(R) - 1):
        dev = R.iloc[i - 1] - R.iloc[i - 1].mean()
        w = -(dev / dev.abs().sum()).values if vix.loc[R.index[i - 1]] > gate else np.zeros(len(SEC))
        out.append(R.iloc[i].values @ w - np.abs(w - prev).sum() * 1e-4)
        prev = w
    r = pd.Series(out, index=R.index[1:-1])
    on = (r != 0).mean()
    rows.append(dict(vix_gate=gate, share_of_days_trading=on, net_pct_per_year=100 * r.mean() * 252,
                     net_sharpe=r.mean() / r.std() * np.sqrt(252),
                     **{f"net_pct_{p}": 100 * r[str(a):str(b)].mean() * 252 for p, (a, b) in
                        {"2003-08": (2003, 2008), "2009-15": (2009, 2015), "2016-21": (2016, 2021), "2022-26": (2022, 2026)}.items()}))
V = pd.DataFrame(rows)
V.to_csv("out/reversal_vix_gate.csv", index=False)
print("\n(h) one-day sector reversal, traded only when yesterday's VIX close was above a fixed level, net of 1 bp per side\n", V.round(2).to_string(index=False))
