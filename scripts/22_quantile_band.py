"""Stage 22 (extension): the posterior as a QUANTILE of the band, not a veto -- and the A/B confound broken.

Two changes on stage 21.

(1) The proposal's gate (eq. 4) is a veto: it refuses to open unless 90% of draws agree. That makes the strategy trade
    rarely and, worse, says nothing about the exit -- a position opened on a wide spread may never reach a target set from
    the same posterior. Replacing the veto with a QUANTILE of the band distribution keeps trading continuous and prices
    uncertainty inside Bertram's own formula:

        m*_draw = m*(s_draw, c)  for every posterior draw        band = quantile_q(m*_draw)

    q = 0.5 is the posterior median (policy B). q = 0.75, 0.90 demand a wider deviation exactly when the posterior is
    unsure about the scale, and the band collapses back to the median when it is confident. No trade is ever refused, so
    every opened position has a reachable target.

(2) Stage 21 changed TWO things between A and B -- the estimator (MLE vs posterior) and the centre (window long-run mean
    vs filtered centre). A2 isolates the second: MLE scale, filtered centre. A -> A2 is the moving-centre model's
    contribution; A2 -> B is the posterior's.

No lookahead: beta and the pair ranking come from the 504 sessions ending at f (experiments/wide_stock_screen), the
posterior from the 252 sessions ending at each anchor, covariates are backward-looking rolling statistics standardised on
the trailing window, and every fill is the NEXT close. Development data 2003-2012 only.
Output: results/extension/tables/quantile_band.csv, quantile_daily.csv.gz
"""
import os
import sys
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

WIN, REFIT, HOLD, STOP = 252, 5, 20, 4.0
ITERS, WARMUP, CHAINS = 1200, 800, 8
COSTS_BP = (2, 5, 10)
QS = (0.75, 0.90)
NPAIRS = int(os.environ.get("NPAIRS", 400))
NAMES = ["A MLE plug-in", "A2 MLE scale, filtered centre", "B posterior median"] + [f"E band q={q:.2f}" for q in QS]


def covariates(s, dv):
    """(T, 2) backward-looking covariates: the spread's own 20-day realised vol and the larger leg's dollar volume,
    each as a log ratio to its trailing 60-session median. Value at t uses data up to t only."""
    S = pd.Series(s)
    rv = S.diff().rolling(20).std()
    z1 = np.log(rv / rv.rolling(60, min_periods=20).median())
    V = pd.Series(dv).replace(0.0, np.nan)
    z2 = np.log(V / V.rolling(60, min_periods=20).median())
    return np.nan_to_num(np.clip(np.column_stack([z1.values, z2.values]), -3, 3))


def one(key, s, beta, dv, seed):
    """Per-anchor posterior summaries; the band is formed per cost afterwards so one MH run serves all costs."""
    rng = np.random.default_rng(seed)
    T = len(s)
    Z = covariates(s, dv)
    sam = MultiCovPathMCMC(chains=CHAINS, rng=rng, load_sd=1.0)
    anchors = {}
    for a in range(WIN, T, REFIT):
        w, Zw = s[a - WIN + 1:a + 1], Z[a - WIN + 1:a + 1]
        if not np.isfinite(w).all():
            continue
        Zs = (Zw - Zw.mean(0)) / (Zw.std(0) + 1e-9)
        th = sam.run(w, Zs, iters=ITERS, warmup=WARMUP, thin=5).reshape(-1, 7)
        mcent = sam.centre_K(w, Zs, th[::10])[0]
        _, s_mle, mu_mle = ou_mle(w)
        anchors[a] = (float(mu_mle), float(s_mle), th[:, 1].copy(), float(np.mean(mcent)))
    daily = {}
    for bp in COSTS_BP:
        c = bp * 1e-4
        store = {n: dict(mu=np.full(T, np.nan), b=np.full(T, np.nan), s=np.full(T, np.nan)) for n in NAMES}
        for a, (mu_mle, s_mle, sdraw, mu_po) in anchors.items():
            sl = slice(a, min(a + REFIT, T))
            md = m_star(sdraw, c)                      # the band's own posterior distribution
            s_po = float(np.median(sdraw))
            spec = [("A MLE plug-in", mu_mle, float(m_star(s_mle, c)), s_mle),
                    ("A2 MLE scale, filtered centre", mu_po, float(m_star(s_mle, c)), s_mle),
                    ("B posterior median", mu_po, float(np.median(md)), s_po)]
            spec += [(f"E band q={q:.2f}", mu_po, float(np.quantile(md, q)), s_po) for q in QS]
            for n, mu_, b_, s_ in spec:
                store[n]["mu"][sl], store[n]["b"][sl], store[n]["s"][sl] = mu_, b_, s_
        for n in NAMES:
            d = store[n]
            ok = np.isfinite(d["mu"]) & np.isfinite(d["b"])
            pnl = trade(s, np.nan_to_num(d["mu"]), np.nan_to_num(d["b"], nan=1e9), np.nan_to_num(d["s"], nan=1.0),
                        ok, ok, c, WIN, cap=HOLD, stop_k=STOP, delay=1)
            daily[f"{n}|{bp}"] = pnl[0][WIN:] / (1 + beta)
            daily[f"n|{n}|{bp}"] = len(pnl[3])
    return key, daily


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
        jobs.append((row.key, s, row.beta, dv, 22000 + len(jobs)))
        idx.append(dates[f:end])
    print(f"{len(jobs)} pair-periods, MH dimension 7, refit every {REFIT}", flush=True)
    res = Parallel(n_jobs=8, verbose=1)(delayed(one)(*j) for j in jobs)
    sh = lambda r: r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else np.nan
    rows, books = [], {}
    for n in NAMES:
        for bp in COSTS_BP:
            frames = [pd.Series(dd[f"{n}|{bp}"], index=ix) for (_, dd), ix in zip(res, idx)]
            book = pd.concat(frames).groupby(level=0).mean().sort_index()
            books[f"{n}|{bp}"] = book
            eq = np.cumsum(book.values)
            y = book.groupby(book.index.year).sum()
            rows.append(dict(policy=n, cost_bp=bp, sharpe=sh(book), ret_pct=100 * book.mean() * 252,
                             vol_pct=100 * book.std() * np.sqrt(252), t=sh(book) * np.sqrt(len(book) / 252),
                             trades=int(sum(dd[f"n|{n}|{bp}"] for _, dd in res)),
                             max_dd_pct=100 * float((np.maximum.accumulate(np.r_[0, eq]) - np.r_[0, eq]).max()),
                             positive_years=int((y > 0).sum()), years=len(y)))
    T2 = pd.DataFrame(rows)
    paths.ensure()
    T2.round(3).to_csv(paths.EXT_T / "quantile_band.csv", index=False)
    pd.DataFrame(books).to_csv(paths.EXT_T / "quantile_daily.csv.gz")
    pd.set_option("display.width", 220)
    print("\nBOOK-level, equal capital per pair, development 2003-2012\n")
    print(T2.round(2).to_string(index=False))
    print("\nSharpe by policy and cost\n")
    print(T2.pivot(index="policy", columns="cost_bp", values="sharpe").reindex(NAMES).round(2).to_string())
    print("\ntrades\n", T2.pivot(index="policy", columns="cost_bp", values="trades").reindex(NAMES).to_string())


if __name__ == "__main__":
    main()
