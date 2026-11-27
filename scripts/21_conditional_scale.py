"""Stage 21 (extension): does conditioning the OU scale on observables improve Bertram's band?

The first use of the sampler where MH is NECESSARY rather than convenient. Model (project.online.MultiCovPathMCMC):

    x_t = mu_t + y_t,  y OU(half-life h, stationary sd s),  mu_t = mu_{t-1} + N(0, q_t)
    log v_t = log v0 + gamma.z_t     how noisy today is  (transitory; v0 = s^2 (1 - phi^2))
    log q_t = log q0 + delta.z_t     how permanent today is

with K = 2 causal covariates: the spread's own trailing realised vol, and the larger leg's dollar volume, each as a log
ratio to its trailing 60-session median, winsorised at +-3 and standardised on the trailing window. Dimension 3 + 2K = 7
plus the latent path, so direct integration is out and Metropolis-Hastings is the only option.

The band is Bertram's own m*(s, c), UNCHANGED. The only difference is which s goes into it: the policies are

    A  MLE plug-in              constant s from the window                      (the proposal's baseline)
    B  posterior plug-in        posterior median s, constant                    (uncertainty, no covariates)
    C  conditional scale        s_t = s sqrt(exp(gamma.z_t)), today's covariates (the extension)
    D  conditional + gate       C, with the proposal's posterior gate on top

C is Bertram applied correctly to a time-varying scale, not a widened band: on a quiet day the band is NARROWER.
Centre is the filtered centre in every case. Development data 2003-2012 only.
Output: results/extension/tables/conditional_scale.csv, conditional_daily.csv.gz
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
from project.features import posterior_gate
from project.models import m_star, ou_mle
from project.online import LOG2, MultiCovPathMCMC
from project.simtrade import trade

WIN, REFIT, HOLD, STOP = 252, 10, 20, 4.0
ITERS, WARMUP, CHAINS = 1200, 800, 8
COSTS_BP = (2, 5, 10)
P0, U0 = 0.90, 0.25
NPAIRS = int(os.environ.get("NPAIRS", 250))
NAMES = ["A MLE plug-in", "B posterior plug-in", "C conditional scale", "D conditional + gate"]


def covariates(s, dv):
    """(T, 2) causal covariates for the spread series s and the larger leg's dollar volume dv (same index).
    Both are log ratios to a trailing 60-session median, so they are known at t and roughly stationary."""
    S = pd.Series(s)
    rv = S.diff().rolling(20).std()
    z1 = np.log(rv / rv.rolling(60, min_periods=20).median())
    V = pd.Series(dv)
    z2 = np.log(V / V.rolling(60, min_periods=20).median())
    Z = np.column_stack([z1.values, z2.values])
    return np.nan_to_num(np.clip(Z, -3, 3))


def one(key, s, beta, dv, seed):
    rng = np.random.default_rng(seed)
    T = len(s)
    Z = covariates(s, dv)
    sam = MultiCovPathMCMC(chains=CHAINS, rng=rng, load_sd=1.0)
    store = {n: dict(mu=np.full(T, np.nan), h=np.full(T, np.nan), s=np.full(T, np.nan),
                     g=np.zeros(T, bool)) for n in NAMES}
    diag = []
    for a in range(WIN, T, REFIT):
        w, Zw = s[a - WIN + 1:a + 1], Z[a - WIN + 1:a + 1]
        if not np.isfinite(w).all():
            continue
        Zs = (Zw - Zw.mean(0)) / (Zw.std(0) + 1e-9)                 # standardise on the trailing window only
        th = sam.run(w, Zs, iters=ITERS, warmup=WARMUP, thin=5).reshape(-1, 7)
        s_po = np.median(th[:, 1])
        gam = th[:, 3:5]
        mcent = sam.centre_K(w, Zs, th[::10])[0]
        mu_po = float(np.mean(mcent))
        _, s_mle, mu_mle = ou_mle(w)
        diag.append(dict(key=key, anchor=a, s_mle=s_mle, s_post=s_po,
                         g1=np.median(gam[:, 0]), g2=np.median(gam[:, 1]),
                         g1_lo=np.quantile(gam[:, 0], .05), g1_hi=np.quantile(gam[:, 0], .95),
                         d1=np.median(th[:, 5]), d2=np.median(th[:, 6]),
                         d1_lo=np.quantile(th[:, 5], .05), d1_hi=np.quantile(th[:, 5], .95)))
        nxt = min(a + REFIT, T)
        for t in range(a, nxt):
            zt = (Z[t] - Zw.mean(0)) / (Zw.std(0) + 1e-9)           # today's covariate, same scaling
            scale = np.sqrt(np.exp(np.clip(gam @ zt, -4, 4)))       # per-draw local scale multiplier
            sd_cond = th[:, 1] * scale                              # today's scale, one value per posterior draw
            s_cond = float(np.median(sd_cond))
            for n, mu_, s_ in (("A MLE plug-in", mu_mle, s_mle), ("B posterior plug-in", mu_po, s_po),
                               ("C conditional scale", mu_po, s_cond), ("D conditional + gate", mu_po, s_cond)):
                store[n]["mu"][t], store[n]["s"][t] = mu_, s_
            store["D conditional + gate"].setdefault("draws", {})[t] = (mcent, sd_cond[::10])
    daily = {}
    for bp in COSTS_BP:
        c = bp * 1e-4
        for n in NAMES:
            d = store[n]
            h = np.where(np.isfinite(d["s"]), m_star(np.nan_to_num(d["s"], nan=1.0), c), np.nan)
            ok = np.isfinite(d["mu"]) & np.isfinite(h)
            gl = gs = ok
            if n.startswith("D"):
                gl, gs = ok.copy(), ok.copy()
                for t, (mc, sdc) in d.get("draws", {}).items():
                    gl[t] = ok[t] and posterior_gate(s[t], mc, sdc, c, +1, P0, U0)
                    gs[t] = ok[t] and posterior_gate(s[t], mc, sdc, c, -1, P0, U0)
            pnl = trade(s, np.nan_to_num(d["mu"]), np.nan_to_num(h, nan=1e9), np.nan_to_num(d["s"], nan=1.0),
                        gl, gs, c, WIN, cap=HOLD, stop_k=STOP, delay=1)[0]
            daily[f"{n}|{bp}"] = pnl[WIN:] / (1 + beta)
    return key, daily, diag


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
        jobs.append((row.key, s, row.beta, dv, 21000 + len(jobs)))
        idx.append(dates[f:end])
    print(f"{len(jobs)} pair-periods, MH dimension 7 + latent path", flush=True)
    res = Parallel(n_jobs=8, verbose=1)(delayed(one)(*j) for j in jobs)
    sh = lambda r: r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else np.nan
    rows, books = [], {}
    for n in NAMES:
        for bp in COSTS_BP:
            frames = [pd.Series(dd[f"{n}|{bp}"], index=ix) for (_, dd, _), ix in zip(res, idx)]
            book = pd.concat(frames).groupby(level=0).mean().sort_index()
            books[f"{n}|{bp}"] = book
            yrs = len(book) / 252
            eq = np.cumsum(book.values)
            y = book.groupby(book.index.year).sum()
            rows.append(dict(policy=n, cost_bp=bp, sharpe=sh(book), ret_pct=100 * book.mean() * 252,
                             vol_pct=100 * book.std() * np.sqrt(252), t=sh(book) * np.sqrt(yrs),
                             max_dd_pct=100 * float((np.maximum.accumulate(np.r_[0, eq]) - np.r_[0, eq]).max()),
                             positive_years=int((y > 0).sum()), years=len(y)))
    T2 = pd.DataFrame(rows)
    paths.ensure()
    T2.round(3).to_csv(paths.EXT_T / "conditional_scale.csv", index=False)
    pd.DataFrame(books).to_csv(paths.EXT_T / "conditional_daily.csv.gz")
    G = pd.DataFrame([r for _, _, dg in res for r in dg])
    G.round(4).to_csv(paths.EXT_T / "conditional_loadings.csv", index=False)
    pd.set_option("display.width", 220)
    print("\nBOOK-level results, equal capital per pair, development 2003-2012\n")
    print(T2.round(2).to_string(index=False))
    print("\nloadings across all refits (median over pair-anchors)\n")
    print(f"  gamma_1 realised vol  {G.g1.median():+.3f}   share of fits with 90% excluding 0: "
          f"{100 * ((G.g1_lo > 0) | (G.g1_hi < 0)).mean():.0f}%   median 90% width {(G.g1_hi - G.g1_lo).median():.2f}")
    print(f"  gamma_2 volume        {G.g2.median():+.3f}")
    print(f"  delta_1 realised vol  {G.d1.median():+.3f}   share of fits with 90% excluding 0: "
          f"{100 * ((G.d1_lo > 0) | (G.d1_hi < 0)).mean():.0f}%   median 90% width {(G.d1_hi - G.d1_lo).median():.2f}")
    print(f"  delta_2 volume        {G.d2.median():+.3f}")


if __name__ == "__main__":
    main()
