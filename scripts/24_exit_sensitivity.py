"""Stage 24 (extension): how much do the arbitrary exit constants matter?

The proposal freezes a 20-session holding cap and a stop at 4s. Bertram's rule has neither: the first-passage time is
random and the model gives its distribution. This runs the SAME posterior fits (one MH run per anchor, shared by every
configuration) and varies only the exit rules, to see whether the result depends on them.

  cap     10 | 20 | 40 | none     sessions before a position is closed regardless
  stop    4s | none               adverse displacement beyond the entry band, in units of the fitted scale
  target  frozen | moving         band frozen at entry (the proposal) vs re-read each day from the current filtered
                                  centre and posterior-median band ("correct each trade as the estimates change")

Every configuration force-closes at the end of the 126-session trading window, which is the natural horizon: pairs are
re-selected then. That closes positions the cap would otherwise have closed and charges their exit cost. "legacy" is
stage 22's exact setting (no forced close) and must reproduce its 0.62 for B at 5 bp, as a check on this script.

This is a sensitivity table, not a search: the principled setting (no cap, no stop, moving target, close at re-selection)
is named here BEFORE the run. Development data 2003-2012 only, 5 bp round trip.
Output: results/extension/tables/exit_sensitivity.csv
"""
import os
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/selective_pairs"))
import run_crsp

run_crsp.RAW = ROOT / "data/raw/equity"
from project import paths
from project.models import m_star, ou_mle
from project.online import MultiCovPathMCMC
from project.simtrade import trade

WIN, REFIT, C = 252, 5, 5e-4
ITERS, WARMUP, CHAINS = 1200, 800, 8
NPAIRS = int(os.environ.get("NPAIRS", 400))
INF = 10 ** 9
CAPS, STOPS, TARGETS = (10, 20, 40, INF), (4.0, INF), ("frozen", "moving")
CONFIGS = [("legacy", 20, 4.0, False, False)] + [
    (f"cap {'none' if cap == INF else cap} | stop {'none' if st == INF else '4s'} | {tg}", cap, st, tg == "moving", True)
    for cap, st, tg in product(CAPS, STOPS, TARGETS)]
POLICIES = ("A MLE plug-in", "B posterior median")


def covariates(s, dv):
    S = pd.Series(s)
    rv = S.diff().rolling(20).std()
    z1 = np.log(rv / rv.rolling(60, min_periods=20).median())
    V = pd.Series(dv).replace(0.0, np.nan)
    z2 = np.log(V / V.rolling(60, min_periods=20).median())
    return np.nan_to_num(np.clip(np.column_stack([z1.values, z2.values]), -3, 3))


def one(key, s, beta, dv, seed):
    rng = np.random.default_rng(seed)
    T = len(s)
    Z = covariates(s, dv)
    sam = MultiCovPathMCMC(chains=CHAINS, rng=rng, load_sd=1.0)
    d = {p: dict(mu=np.full(T, np.nan), b=np.full(T, np.nan), s=np.full(T, np.nan)) for p in POLICIES}
    for a in range(WIN, T, REFIT):
        w, Zw = s[a - WIN + 1:a + 1], Z[a - WIN + 1:a + 1]
        if not np.isfinite(w).all():
            continue
        Zs = (Zw - Zw.mean(0)) / (Zw.std(0) + 1e-9)
        th = sam.run(w, Zs, iters=ITERS, warmup=WARMUP, thin=5).reshape(-1, 7)
        mu_po = float(np.mean(sam.centre_K(w, Zs, th[::10])[0]))
        _, s_mle, mu_mle = ou_mle(w)
        sl = slice(a, min(a + REFIT, T))
        s_po = float(np.median(th[:, 1]))
        d["A MLE plug-in"]["mu"][sl], d["A MLE plug-in"]["b"][sl], d["A MLE plug-in"]["s"][sl] = mu_mle, float(m_star(s_mle, C)), s_mle
        d["B posterior median"]["mu"][sl], d["B posterior median"]["b"][sl], d["B posterior median"]["s"][sl] = \
            mu_po, float(np.median(m_star(th[:, 1], C))), s_po
    out = {}
    for pol in POLICIES:
        x = d[pol]
        ok = np.isfinite(x["mu"]) & np.isfinite(x["b"])
        for name, cap, st, moving, force in CONFIGS:
            pnl, ent, ext, net = trade(s, np.nan_to_num(x["mu"]), np.nan_to_num(x["b"], nan=1e9),
                                       np.nan_to_num(x["s"], nan=1.0), ok, ok, C, WIN, cap=cap, stop_k=st,
                                       moving=moving, last=T - 1 if force else -1)
            out[(pol, name)] = (pnl[WIN:] / (1 + beta), (ext - ent).tolist())
    return key, out


def main():
    R, P, Q, mem, gics = run_crsp.load()
    d = pd.read_parquet(ROOT / "data/raw/equity/daily.parquet", columns=["permno", "date", "prc", "vol"])
    d = d[d.date <= "2012-12-31"]
    d["dv"] = d.prc.abs() * d.vol
    DV = d.pivot(index="date", columns="permno", values="dv").astype(float)
    DV.index = pd.to_datetime(DV.index)
    DV = DV.reindex(R.index)
    M = pd.read_csv(ROOT / "experiments/wide_stock_screen/out/pairs.csv").sample(n=NPAIRS, random_state=1)
    dates = R.index
    starts = [np.searchsorted(dates, pd.Timestamp(f"{y}-{m:02d}-01")) for y in range(2003, 2013) for m in (1, 7)]
    jobs, idx = [], []
    for _, row in M.iterrows():
        f = starts[row.period]
        end = min(f + 126, len(dates))
        a, b = int(row.Y), int(row.X)
        seg = R[[a, b]].iloc[f - WIN:end]
        if seg.iloc[:WIN].isna().any().any():
            continue
        li = np.log((1 + seg).cumprod())
        s = (li[a] - row.beta * li[b]).ffill().values
        dv = DV[[a, b]].iloc[f - WIN:end].max(axis=1).ffill().values
        if len(dv) != len(s) or not np.isfinite(dv[:WIN]).all():
            continue
        jobs.append((row.key, s, row.beta, dv, 22000 + len(jobs)))        # same seeds as stage 22
        idx.append(dates[f:end])
    print(f"{len(jobs)} pair-periods, {len(CONFIGS)} exit configurations x {len(POLICIES)} policies", flush=True)
    res = Parallel(n_jobs=8, verbose=1)(delayed(one)(*j) for j in jobs)
    sh = lambda r: r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else np.nan
    rows = []
    for pol in POLICIES:
        for name, *_ in CONFIGS:
            book = pd.concat([pd.Series(o[(pol, name)][0], index=ix) for (_, o), ix in zip(res, idx)]
                             ).groupby(level=0).mean().sort_index()
            held = np.array([h for _, o in res for h in o[(pol, name)][1]])
            y = book.groupby(book.index.year).sum()
            rows.append(dict(policy=pol, config=name, sharpe=sh(book), ret_pct=100 * book.mean() * 252,
                             vol_pct=100 * book.std() * np.sqrt(252), trades=len(held),
                             mean_days=held.mean() if len(held) else np.nan,
                             p90_days=np.quantile(held, .9) if len(held) else np.nan,
                             positive_years=int((y > 0).sum()), years=len(y)))
    T2 = pd.DataFrame(rows)
    paths.ensure()
    T2.round(3).to_csv(paths.EXT_T / "exit_sensitivity.csv", index=False)
    pd.set_option("display.width", 220)
    print("\nBook Sharpe at 5 bp by exit configuration, development 2003-2012\n")
    P = T2.pivot(index="config", columns="policy", values="sharpe").reindex([c[0] for c in CONFIGS])
    P["B trades"] = T2[T2.policy == "B posterior median"].set_index("config").trades
    P["B mean days"] = T2[T2.policy == "B posterior median"].set_index("config").mean_days
    P["B p90 days"] = T2[T2.policy == "B posterior median"].set_index("config").p90_days
    print(P.round(2).to_string())


if __name__ == "__main__":
    main()
