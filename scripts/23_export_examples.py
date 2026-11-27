"""Stage 23: export a few example pairs for plotting -- the spread, the filtered centre, the band, the trades,
and the posterior over (mu, s) that produced them. Policy B (posterior median) at 5 bp. Development data only.
Output: results/extension/tables/examples.json
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/selective_pairs"))
import run_crsp

run_crsp.RAW = ROOT / "data/raw/equity"
from project import paths
from project.models import m_star, ou_mle
from project.online import MultiCovPathMCMC, kalman_centre, LOG2
from project.simtrade import trade

WIN, REFIT, HOLD, STOP, C = 252, 5, 20, 4.0, 5e-4
ITERS, WARMUP, CHAINS = 1500, 1000, 8
NEX = int(os.environ.get("NEX", 4))


def covariates(s, dv):
    S = pd.Series(s)
    rv = S.diff().rolling(20).std()
    z1 = np.log(rv / rv.rolling(60, min_periods=20).median())
    V = pd.Series(dv).replace(0.0, np.nan)
    z2 = np.log(V / V.rolling(60, min_periods=20).median())
    return np.nan_to_num(np.clip(np.column_stack([z1.values, z2.values]), -3, 3))


def one(key, s, beta, dv, names, seed):
    rng = np.random.default_rng(seed)
    T = len(s)
    Z = covariates(s, dv)
    sam = MultiCovPathMCMC(chains=CHAINS, rng=rng, load_sd=1.0)
    mu = np.full(T, np.nan); band = np.full(T, np.nan); sc = np.full(T, np.nan)
    mu_lo = np.full(T, np.nan); mu_hi = np.full(T, np.nan)
    b_lo = np.full(T, np.nan); b_hi = np.full(T, np.nan)
    post = None
    for a in range(WIN, T, REFIT):
        w, Zw = s[a - WIN + 1:a + 1], Z[a - WIN + 1:a + 1]
        if not np.isfinite(w).all():
            continue
        Zs = (Zw - Zw.mean(0)) / (Zw.std(0) + 1e-9)
        th = sam.run(w, Zs, iters=ITERS, warmup=WARMUP, thin=5).reshape(-1, 7)
        cm, cv = sam.centre_K(w, Zs, th[::10])
        cdraw = cm + np.sqrt(np.maximum(cv, 0)) * rng.standard_normal(len(cm))
        md = m_star(th[:, 1], C)
        sl = slice(a, min(a + REFIT, T))
        mu[sl], sc[sl], band[sl] = np.median(cdraw), np.median(th[:, 1]), np.median(md)
        mu_lo[sl], mu_hi[sl] = np.quantile(cdraw, .05), np.quantile(cdraw, .95)
        b_lo[sl], b_hi[sl] = np.quantile(md, .05), np.quantile(md, .95)
        if a == WIN:                                        # keep the first window's posterior for the scatter
            post = dict(h=th[:, 0].tolist(), s=th[:, 1].tolist(), mstar=md.tolist(), centre=cdraw.tolist())
    ok = np.isfinite(mu) & np.isfinite(band)
    pnl, ent, ext, net = trade(s, np.nan_to_num(mu), np.nan_to_num(band, nan=1e9), np.nan_to_num(sc, nan=1.0),
                               ok, ok, C, WIN, cap=HOLD, stop_k=STOP, delay=1)
    _, s_mle, mu_mle = ou_mle(s[:WIN])
    eq = np.cumsum(pnl[WIN:]) / (1 + beta)
    return dict(key=key, names=names, beta=float(beta),
                spread=np.round(s, 5).tolist(), mu=np.round(mu, 5).tolist(),
                mu_lo=np.round(mu_lo, 5).tolist(), mu_hi=np.round(mu_hi, 5).tolist(),
                band=np.round(band, 5).tolist(), b_lo=np.round(b_lo, 5).tolist(), b_hi=np.round(b_hi, 5).tolist(),
                win=WIN, mu_mle=float(mu_mle), s_mle=float(s_mle), post=post,
                trades=[dict(e=int(e), x=int(x), net=float(n / (1 + beta))) for e, x, n in zip(ent, ext, net)],
                equity=np.round(eq, 6).tolist())


def main():
    R, P, Q, mem, gics = run_crsp.load()
    d = pd.read_parquet(ROOT / "data/raw/equity/daily.parquet", columns=["permno", "date", "prc", "vol"])
    d = d[d.date <= "2012-12-31"]
    d["dv"] = d.prc.abs() * d.vol
    DV = d.pivot(index="date", columns="permno", values="dv").astype(float)
    DV.index = pd.to_datetime(DV.index)
    DV = DV.reindex(R.index)
    try:
        nm = pd.read_parquet(ROOT / "data/raw/equity/daily.parquet", columns=["permno", "ticker"]).dropna()
        TIC = nm.groupby("permno").ticker.last().to_dict()
    except Exception:
        TIC = {}
    M = pd.read_csv(ROOT / "experiments/wide_stock_screen/out/pairs.csv")
    M = M[M["rank"] < 12].sample(frac=1, random_state=3)
    dates = R.index
    starts = [np.searchsorted(dates, pd.Timestamp(f"{y}-{m:02d}-01")) for y in range(2003, 2013) for m in (1, 7)]
    out = []
    for _, row in M.iterrows():
        if len(out) >= NEX:
            break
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
        names = [str(TIC.get(a, a)), str(TIC.get(b, b))]
        e = one(row.key, s, float(row.beta), dv, names, 23000 + len(out))
        e["dates"] = [str(x.date()) for x in dates[f - WIN:end]]
        e["group"] = str(row.get("group", ""))
        e["start"] = str(dates[f].date())
        out.append(e)
        print(f"  {row.key} {names} {len(e['trades'])} trades", flush=True)
    paths.ensure()
    (paths.EXT_T / "examples.json").write_text(json.dumps(out))
    print(f"wrote {len(out)} examples -> {paths.EXT_T / 'examples.json'}")


if __name__ == "__main__":
    main()
