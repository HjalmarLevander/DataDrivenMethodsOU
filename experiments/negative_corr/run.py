"""Can you build something on negatively correlated assets? A walk-forward screen over 30 liquid multi-asset ETFs, 2008-2026.

Design fixed before running. The maths first: for assets A and B with Cov(A, B) < 0, the LOW-variance combination is the SUM
(Var(A + bB) = VarA + b^2 VarB + 2b Cov falls as Cov goes negative), not the difference. So negative correlation is a reason to
hold both, and the spread version is a leveraged directional bet. Both are tested.

Every January and July: formation = the previous 252 sessions; select the 10 most negatively correlated pairs (NEG), the 10 most
positively correlated (POS) and 10 random pairs (RAND); freeze everything; then measure over the next 126 sessions:
 1  PERSISTENCE (the make-or-break question): the realised correlation of the selected pairs, and the slope of out-of-sample
    correlation on formation correlation across all pairs. Slope 1 = persists perfectly, 0 = formation correlation is noise.
 2  DIVERSIFICATION: a volatility-balanced long-both portfolio per pair, weights frozen from the formation window. Its Sharpe and
    its diversification ratio (portfolio volatility divided by the weighted average of the legs' volatility; below 1 = a real hedge).
 3  THE SPREAD VERSION: for the NEG pairs, the 5-session reversion slope of the stationary (sum) combination against a
    shuffled-increment random-walk control.
 4  A WHOLE-UNIVERSE BOOK: inverse-volatility weights over all 30 assets, frozen each period, against 60/40 and SPY alone.
Costs: one quoted-spread tier per leg on each rebalance (2 fills per leg per period), stated per ticker.
Run: PYTHONPATH=../../src caffeinate -i ../../.venv/bin/python run.py     Output: out/*.csv, out/summary.json
"""
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

FORM, TRADE, FWD, K = 252, 126, 5, 10
C = pd.read_csv("data/close.csv", index_col=0, parse_dates=True).drop(columns=["^VIX"])
R = C.pct_change(fill_method=None)
GOOD = R.isna().mean(1) <= 0.2                        # drop part-days where most of the panel is missing (5 rows)
C, R = C[GOOD], R[GOOD]
CLASS = {**{t: "equity" for t in "SPY QQQ IWM EFA EEM XLE XLF XLK XLP XLU XLV XLY XLI XLB VNQ".split()},
         **{t: "bond" for t in "TLT IEF SHY LQD AGG TIP HYG".split()},
         **{t: "commodity" for t in "GLD SLV DBC USO GDX".split()},
         **{t: "currency" for t in "UUP FXE FXY".split()}}
BP = {**{t: 1 for t in "SPY QQQ IWM EFA EEM XLE XLF XLK XLP XLU XLV XLY XLI XLB TLT IEF GLD".split()},
      **{t: 3 for t in "VNQ SHY LQD AGG TIP HYG SLV GDX UUP FXE FXY".split()}, "DBC": 8, "USO": 3}
sh = lambda r: np.mean(r) / np.std(r) * np.sqrt(252) if len(r) > 5 and np.std(r) > 0 else np.nan
Path("out").mkdir(exist_ok=True)

dates = R.index
starts = [np.searchsorted(dates, pd.Timestamp(f"{y}-{m:02d}-01")) for y in range(2008, 2027) for m in (1, 7)]
starts = [f for f in starts if FORM <= f < len(dates) - 20]
rng = np.random.default_rng(11)
pair_rows, book_rows, all_corr = [], [], []

for p, f in enumerate(starts):
    F = R.iloc[f - FORM:f]
    end = min(f + TRADE, len(dates))
    ok = [c for c in R.columns if F[c].notna().mean() > 0.98 and R[c].iloc[f:end].notna().mean() > 0.98]
    if len(ok) < 5:
        continue
    T = R.iloc[f:end][ok].fillna(0.0)                 # a stray missing day earns nothing
    F = F[ok].fillna(0.0)
    cf, co, vf = F.corr(), T.corr(), F.std()
    cand = [(cf.at[a, b], a, b) for a, b in combinations(ok, 2)]
    all_corr += [dict(period=p, a=a, b=b, form=c, oos=co.at[a, b]) for c, a, b in cand]
    sel = {"NEG": sorted(cand)[:K], "POS": sorted(cand)[-K:]}
    idx = rng.choice(len(cand), K, replace=False)
    sel["RAND"] = [cand[i] for i in idx]
    for grp, lst in sel.items():
        for c0, a, b in lst:
            wa, wb = (1 / vf[a]), (1 / vf[b])
            wa, wb = wa / (wa + wb), wb / (wa + wb)
            both = (T[a] * wa + T[b] * wb).dropna()
            legs_vol = wa * T[a].std() + wb * T[b].std()
            cost = 2 * (wa * BP[a] + wb * BP[b]) * 1e-4                       # in and out once over the period
            spread = (T[a] * wa - T[b] * wb).dropna()
            # the stationary (sum) combination in logs, formation + test, weights frozen
            lg = np.log(C[[a, b]]).iloc[f - FORM:end].ffill()
            s = (wa * lg[a] + wb * lg[b]).values
            sd = s[:FORM].std()
            st = s[FORM:]
            dd = np.diff(st)
            def slope(z):
                xx, yy = (z - z.mean())[:-FWD] / sd, (z[FWD:] - z[:-FWD]) / sd
                m = np.isfinite(xx) & np.isfinite(yy)
                return np.polyfit(xx[m], yy[m], 1)[0] if m.sum() > 10 and np.std(xx[m]) > 0 else np.nan
            null = np.mean([slope(np.r_[st[0], st[0] + np.cumsum(rng.permutation(dd))]) for _ in range(20)])
            pair_rows.append(dict(period=p, group=grp, pair=f"{a}/{b}", classes="-".join(sorted({CLASS[a], CLASS[b]})),
                                  form_corr=c0, oos_corr=co.at[a, b], both_sharpe=sh(both), both_ret=both.mean() * 252,
                                  both_net_ret=both.mean() * 252 - cost * 252 / len(both), both_vol=both.std() * np.sqrt(252),
                                  div_ratio=both.std() / legs_vol, spread_sharpe=sh(spread), spread_vol=spread.std() * np.sqrt(252),
                                  sum_slope=slope(st), sum_null=null))
    # whole-universe inverse-volatility book
    w = (1 / vf) / (1 / vf).sum()
    rp = (T * w).sum(1)
    sixty = 0.6 * T["SPY"] + 0.4 * T["IEF"]
    book_rows.append(pd.DataFrame(dict(date=T.index, risk_parity=rp.values, sixty_forty=sixty.values, spy=T["SPY"].values,
                                       n_assets=len(ok), period=p)))

P = pd.DataFrame(pair_rows)
P.to_csv("out/pairs.csv", index=False)
A = pd.DataFrame(all_corr)
A.to_csv("out/all_corr.csv", index=False)
B = pd.concat(book_rows).set_index("date").sort_index()
B = B[~B.index.duplicated(keep="first")]
B.to_csv("out/book.csv")
pd.set_option("display.width", 250)
out = {}

print("1. DOES NEGATIVE CORRELATION PERSIST?")
b, a0 = np.polyfit(A.form, A.oos, 1)
print(f"   all {len(A):,} pair-periods: out-of-sample correlation = {a0:.3f} + {b:.3f} x formation correlation "
      f"(R2 {np.corrcoef(A.form, A.oos)[0,1]**2:.3f})")
g = P.groupby("group", sort=False).agg(form=("form_corr", "mean"), oos=("oos_corr", "mean"),
                                       share_still_negative=("oos_corr", lambda v: (v < 0).mean()),
                                       div_ratio=("div_ratio", "mean"), both_sharpe=("both_sharpe", "median"),
                                       both_net=("both_net_ret", lambda v: 100 * v.mean()), both_vol=("both_vol", lambda v: 100 * v.mean()),
                                       spread_sharpe=("spread_sharpe", "median"), spread_vol=("spread_vol", lambda v: 100 * v.mean()), n=("pair", "size"))
out["persistence"] = dict(slope=b, intercept=a0, r2=float(np.corrcoef(A.form, A.oos)[0, 1] ** 2))
out["groups"] = g.round(4).reset_index().to_dict("records")
print("\n2. THE SELECTED PAIRS, OUT OF SAMPLE (formation correlation -> realised correlation, and what each is worth)")
print(g.round(3).to_string())

print("\n   which asset-class combinations the most-negative screen picks:")
cc = P[P.group == "NEG"].classes.value_counts(normalize=True).head(6)
print("   " + ", ".join(f"{k} {100*v:.0f}%" for k, v in cc.items()))
out["neg_classes"] = {k: float(v) for k, v in cc.items()}

print("\n   robustness: some 'most negative' pairs are mechanical mirrors (UUP against FXE is the dollar against the euro),")
print("   so a long-both portfolio of them is nearly cash. Excluding currency-currency pairs:")
ncc = P[(P.group == "NEG") & (P.classes != "currency")]
print(f"   {len(ncc)} pair-periods: formation {ncc.form_corr.mean():.3f} -> realised {ncc.oos_corr.mean():.3f}, "
      f"still negative {100*(ncc.oos_corr<0).mean():.0f}%, diversification ratio {ncc.div_ratio.mean():.3f}, "
      f"long-both Sharpe {ncc.both_sharpe.median():.2f} at {100*ncc.both_vol.mean():.1f}% volatility")
out["neg_ex_currency"] = dict(n=int(len(ncc)), form=float(ncc.form_corr.mean()), oos=float(ncc.oos_corr.mean()),
                              still_neg=float((ncc.oos_corr < 0).mean()), div_ratio=float(ncc.div_ratio.mean()),
                              both_sharpe=float(ncc.both_sharpe.median()), both_vol=float(ncc.both_vol.mean()),
                              spread_sharpe=float(ncc.spread_sharpe.median()))
print("\n3. THE SPREAD VERSION: does the stationary (sum) combination of a negative pair revert?")
n = P[P.group == "NEG"]
ex = (n.sum_slope - n.sum_null).dropna()
print(f"   NEG pairs: 5-session slope {n.sum_slope.mean():.3f} vs random-walk control {n.sum_null.mean():.3f}; "
      f"excess {ex.mean():+.3f} (t {ex.mean()/ex.std()*np.sqrt(len(ex)):.2f}, {len(ex)} pair-periods)")
out["sum_reversion"] = dict(slope=float(n.sum_slope.mean()), null=float(n.sum_null.mean()), excess=float(ex.mean()),
                            t=float(ex.mean() / ex.std() * np.sqrt(len(ex))), n=int(len(ex)))

print("\n4. A WHOLE-UNIVERSE BOOK (inverse volatility, weights frozen each period) vs 60/40 vs SPY")
rows = []
for lab, col in (("risk parity, 30 assets", "risk_parity"), ("60/40 SPY+IEF", "sixty_forty"), ("SPY alone", "spy")):
    r = B[col].dropna()
    per = {}
    for pl, (y0, y1) in {"2008-12": (2008, 2012), "2013-19": (2013, 2019), "2020-21": (2020, 2021),
                         "2022-23": (2022, 2023), "2024-26": (2024, 2026)}.items():
        per[pl] = sh(r[str(y0):str(y1)])
    rows.append(dict(book=lab, sharpe=sh(r), ret_pct=100 * r.mean() * 252, vol_pct=100 * r.std() * np.sqrt(252),
                     worst_year=100 * r.groupby(r.index.year).sum().min(),
                     worst_dd=100 * float((np.maximum.accumulate(np.r_[0, r.cumsum()]) - np.r_[0, r.cumsum()]).max()), **per))
Bk = pd.DataFrame(rows)
Bk.round(3).to_csv("out/books.csv", index=False)
out["books"] = Bk.round(4).to_dict("records")
print(Bk.round(2).to_string(index=False))
json.dump(out, open("out/summary.json", "w"), default=float, indent=1)
