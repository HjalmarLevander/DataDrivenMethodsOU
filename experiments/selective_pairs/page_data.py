"""Every number on the selective-pairs page, read from out/ (no hand-copied figures). Usage: python page_data.py > out/page_data.json"""
import json

import numpy as np
import pandas as pd

S = {u: pd.read_csv(f"out/{u}_summary.csv") for u in ("crsp", "etf")}
summary = {u: s.round(4).to_dict("records") for u, s in S.items()}
curves = {}
for u in ("crsp", "etf"):
    D = pd.read_csv(f"out/{u}_pair_daily.csv.gz", parse_dates=["date"])
    d = D[D.variant == "primary"]
    c = {b: 100 * d[d.book == b].groupby("date").net.mean().cumsum() for b in ("LOW-W", "HIGH-W")}
    w = pd.DataFrame(c).resample("W-FRI").last().dropna()
    curves[u] = dict(dates=[x.strftime("%Y-%m-%d") for x in w.index], low=w["LOW-W"].round(3).tolist(), high=w["HIGH-W"].round(3).tolist())
years = {u: pd.read_csv(f"out/{u}_by_year.csv", index_col=0).round(2).reset_index().to_dict("records") for u in ("crsp", "etf")}
pairs = {u: pd.read_csv(f"out/{u}_pairs.csv") for u in ("crsp", "etf")}
wstats = {u: dict(w=p.groupby("book").w.median().round(3).to_dict(), hl=p.groupby("book").hl.median().round(1).to_dict(), n=len(p))
          for u, p in pairs.items()}
import numpy as np
stats = json.load(open("out/stats.json"))
div = json.load(open("out/diversification.json"))
nul = json.load(open("out/null_best.json"))
sb = json.load(open("../stock_bond/out/summary.json"))
# the rolling stock-bond correlation, for the closing section
C = pd.read_csv("../stock_bond/data/close.csv", index_col=0, parse_dates=True)
R = C.pct_change(fill_method=None)
cor = pd.DataFrame({k: R["SPY"].rolling(252).corr(R[k]) for k in ("TLT", "IEF")}).dropna().resample("W-FRI").last().dropna()
sb["corr_series"] = dict(dates=[d.strftime("%Y-%m-%d") for d in cor.index], TLT=cor.TLT.round(3).tolist(), IEF=cor.IEF.round(3).tolist())
# the diversification curve, and the same curve if execution paid half the quoted spread
sb_proj = {}
for u in ("crsp", "etf"):
    r = [x for x in S[u].to_dict("records") if x["variant"] == "primary" and x["book"] == "LOW-W"][0]
    rho, pair = div[u]["rho"], div[u]["implied_single_pair_sharpe"]
    half = (r["gross_bp_per_trade"] - 0.5 * r["cost_bp_per_trade"]) / r["net_bp_per_trade"]
    ns = [10, 30, 60, 100, 200, 500]
    mult = [np.sqrt(n / (1 + (n - 1) * rho)) for n in ns]
    sb_proj[u] = dict(n=ns, crossing=[pair * m for m in mult], passive=[pair * half * m for m in mult],
                      rho=rho, half_gain=half, ceiling=pair / np.sqrt(rho), ceiling_passive=pair * half / np.sqrt(rho))
print(json.dumps(dict(summary=summary, curves=curves, years=years, wstats=wstats, reversal=json.load(open("out/reversal_crsp.json")),
                      diag=json.load(open("out/diagnose.json")), stats=stats, div=div, nul=nul, proj=sb_proj, sb=sb), default=float))
