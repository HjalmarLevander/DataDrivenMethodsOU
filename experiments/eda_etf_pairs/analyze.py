"""Summaries of EDA 1 (out/pair_years.csv, out/daily_pnl.csv): per pair, per tier, and whether formation OU-likeness predicts
out-of-sample reversion and profit. Output: out/by_pair.csv, out/by_tier.csv, out/predictive.csv, out/quintiles_w.csv"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

P = pd.read_csv("out/pair_years.csv")
D = pd.read_csv("out/daily_pnl.csv", index_col=0, parse_dates=True)
sharpe = lambda r: r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else np.nan


def per_pair(g):
    d = D[D.pair == g.name]
    yrs = len(d) / 252
    return pd.Series(dict(tier=g.tier.iloc[0], years=len(g), cost_over_sd=g.cost_over_sd.median(), form_w=g.form_w.median(),
                          form_mcmc_hl=g.form_mcmc_hl.median(), form_ar1_hl=g.form_ar1_hl.median(),
                          oos_slope5=g.oos_slope5.mean(), oos_slope5_t=g.oos_slope5.mean() / g.oos_slope5.std() * np.sqrt(len(g)),
                          z60_sharpe=sharpe(d.z60), z60_pct_per_year=100 * d.z60.sum() / yrs, z60_trades_per_year=g.z60_trades.sum() / yrs,
                          bertram_sharpe=sharpe(d.bertram), bertram_pct_per_year=100 * d.bertram.sum() / yrs,
                          bertram_trades_per_year=g.bertram_trades.sum() / yrs))


A = P.groupby("pair", sort=False).apply(per_pair)
A.to_csv("out/by_pair.csv")
tiers = []
for t, g in A.groupby("tier"):
    book = D[D.tier == t].groupby(level=0)[["z60", "bertram"]].mean()       # equal-weight book of the tier's pairs
    tiers.append(dict(tier=t, pairs=len(g), median_form_w=g.form_w.median(), median_form_hl=g.form_mcmc_hl.median(),
                      median_oos_slope5=g.oos_slope5.median(), pairs_with_slope_t_below_minus2=(g.oos_slope5_t < -2).sum(),
                      median_pair_z60_sharpe=g.z60_sharpe.median(), book_z60_sharpe=sharpe(book.z60),
                      median_pair_bertram_sharpe=g.bertram_sharpe.median(), book_bertram_sharpe=sharpe(book.bertram)))
T = pd.DataFrame(tiers)
T.to_csv("out/by_tier.csv", index=False)

pred = []
for f in ("form_w", "form_mcmc_hl", "form_p_hl20", "form_ar1_hl", "form_vr10", "cost_over_sd"):
    for o in ("oos_slope5", "oos_vr10", "z60_net", "bertram_net"):
        r, p = spearmanr(P[f], P[o], nan_policy="omit")
        pred.append(dict(formation=f, outcome=o, spearman=r, p=p))
R = pd.DataFrame(pred)
R.to_csv("out/predictive.csv", index=False)
P["w_quintile"] = pd.qcut(P.form_w, 5, labels=[f"Q{i} {'(lowest w)' if i == 1 else '(highest w)' if i == 5 else ''}".strip() for i in range(1, 6)])
Q = P.groupby("w_quintile", observed=True).agg(w=("form_w", "median"), n=("pair", "size"), oos_slope5=("oos_slope5", "mean"),
                                                oos_vr10=("oos_vr10", "mean"), z60_net_bp=("z60_net", lambda v: 1e4 * v.mean()),
                                                bertram_net_bp=("bertram_net", lambda v: 1e4 * v.mean()))
Q.to_csv("out/quintiles_w.csv")
P["period"] = pd.cut(P.year, [2005, 2012, 2019, 2026], labels=["2006-12", "2013-19", "2020-26"])
E = P.groupby(["period", "tier"], observed=True).agg(oos_slope5=("oos_slope5", "mean"), z60_net_bp=("z60_net", lambda v: 1e4 * v.mean()),
                                                     bertram_net_bp=("bertram_net", lambda v: 1e4 * v.mean()), n=("pair", "size"))
E.to_csv("out/by_period.csv")
pd.set_option("display.width", 250)
print("BY PAIR\n", A.round(3).to_string())
print("\nBY TIER\n", T.round(3).to_string(index=False))
print("\nPREDICTIVE (Spearman, pair-year level)\n", R.pivot(index="formation", columns="outcome", values="spearman").round(3).to_string())
print("\nBY FORMATION w QUINTILE\n", Q.round(3).to_string())
print("\nBY PERIOD\n", E.round(3).to_string())
