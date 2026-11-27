"""Stage 17 (extension): does the volume-aware model actually TRADE better?

Policies on the 300-pair same-industry universe, DEVELOPMENT 2003-2012 (`experiments/wide_stock_screen/out/pairs.csv` supplies each
pair-period's posterior (h, s, w) and frozen hedge ratio; nothing is refitted here). Every policy uses the same rule -- enter at
1.5 x scale, exit at the centre, 4 x scale stop, next-close fills, the actual CRSP quoted spread at every fill -- and differs only in
where the centre and the scale come from:
  A rolling          centre = 60-session mean, scale = 60-session sd                         (the baseline, Sharpe 0.88 / 1.06)
  B volume scale     centre = 60-session mean, scale widened by the model's predicted local variance on high-volume days
  C model centre     centre = filtered centre with gamma = delta = 0, scale = the pair's posterior s   (isolates the model's centre)
  D volume-aware     centre = filtered centre with gamma = 0.4, delta = 0.6, scale = the local s_t     (the full volume-aware model)
D vs C says what the volume terms add; C vs A says what the model's centre adds at all.
(gamma and delta are the pooled estimates from stage 16, fitted on this same development data: 2 parameters on 3M observations.)
Output: results/extension/tables/trade_with_volume.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/selective_pairs"))
import run_crsp

run_crsp.RAW = ROOT / "data/raw/equity"
from pairbook import FORM, trade_pair
from project import paths
from project.online import kalman_centre

GAMMA, DELTA = 0.4, 0.6
COSTS = {"crossing": 1.0, "half": 0.5}


def one(key, s, z, ra, rb, beta, qa, qb, hl, w):
    phi = 2.0 ** (-1.0 / hl)
    sd = s[:FORM].std()
    v0 = sd ** 2 * max(1 - phi ** 2, 1e-12)
    q0 = max(w, 1e-8) / max(1 - w, 1e-8) * v0
    m60 = pd.Series(s).rolling(60).mean().values
    s60 = pd.Series(s).rolling(60).std().values
    pol = {}
    pol["A rolling"] = (m60, s60)
    ratio = np.sqrt((v0 * np.exp(DELTA * z) + q0 * np.exp(GAMMA * z)) / (v0 + q0))
    pol["B volume scale"] = (m60, s60 * ratio)
    for lab, g, d in (("C model centre", 0.0, 0.0), ("D volume-aware", GAMMA, DELTA)):
        qv = q0 * np.exp(g * z)
        vv = v0 * np.exp(d * z)
        vv[0] = qv[0] = 0.0
        cen = kalman_centre(s, hl, sd, vv, qv, s[:FORM].mean(), (5 * sd) ** 2)[0]
        loc = np.sqrt(np.maximum(vv, 1e-16) / max(1 - phi ** 2, 1e-12))
        loc[0] = sd
        pol[lab] = (cen, loc if d != 0.0 else np.full(len(s), sd))
        pol[lab.replace("C ", "C2 ").replace("D ", "D2 ") + " + rolling sd"] = (cen, s60)   # isolates the CENTRE
    out = {"key": key}
    daily = {}
    for name, (cen, scale) in pol.items():
        for cl, f in COSTS.items():
            net, gross, tr = trade_pair(s, ra, rb, beta, f * qa, f * qb, FORM, cen, 1.5 * scale, 4.0 * scale,
                                        news=False, hold=10 ** 9)
            out[f"{name}|{cl}"] = float(np.sum(net))
            out[f"n|{name}|{cl}"] = len(tr)
            daily[f"{name}|{cl}"] = net
    return out, daily


def main():
    R, P, Q, mem, gics = run_crsp.load()
    d = pd.read_parquet(ROOT / "data/raw/equity/daily.parquet", columns=["permno", "date", "prc", "vol"])
    d = d[d.date <= "2012-12-31"]
    d["dv"] = d.prc.abs() * d.vol
    DV = d.pivot(index="date", columns="permno", values="dv").astype(float)
    DV.index = pd.to_datetime(DV.index)
    DV = DV.reindex(R.index)
    M = pd.read_csv(ROOT / "experiments/wide_stock_screen/out/pairs.csv")
    dates = R.index
    starts = [np.searchsorted(dates, pd.Timestamp(f"{y}-{m:02d}-01")) for y in range(2003, 2013) for m in (1, 7)]
    jobs, idx = [], []
    for _, row in M.iterrows():
        f = starts[row.period]
        end = min(f + 126, len(dates))
        a, b = int(row.Y), int(row.X)
        seg = R[[a, b]].iloc[f - FORM:end]
        if seg.iloc[:FORM].isna().any().any():
            continue
        li = np.log((1 + seg).cumprod())
        s = (li[a] - row.beta * li[b]).ffill().values
        v = DV[[a, b]].iloc[f - FORM - 60:end]
        zz = np.log(v / v.rolling(60, min_periods=20).median()).iloc[60:]
        z = np.nan_to_num(zz.max(axis=1).values)
        z = (z - z[:FORM].mean()) / (z[:FORM].std() + 1e-12)      # standardised on the FORMATION window only
        if len(z) != len(s):
            continue
        tr = slice(f, end)
        jobs.append((row.key, s, z, R[a].iloc[tr].values, R[b].iloc[tr].values, row.beta,
                     Q[a].iloc[tr].ffill().fillna(0.002).values, Q[b].iloc[tr].ffill().fillna(0.002).values,
                     float(row.hl), float(row.w)))
        idx.append(dates[f:end])
    print(f"{len(jobs)} pair-periods", flush=True)
    res = Parallel(n_jobs=8, verbose=1)(delayed(one)(*j) for j in jobs)
    sh = lambda r: r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else np.nan
    rows = []
    for name in ("A rolling", "B volume scale", "C model centre", "D volume-aware",
                 "C2 model centre + rolling sd", "D2 volume-aware + rolling sd"):
        for cl in COSTS:
            frames = [pd.Series(d[f"{name}|{cl}"], index=ix) for (_, d), ix in zip(res, idx)]
            book = pd.concat(frames).groupby(level=0).mean().sort_index()
            n = sum(o[f"n|{name}|{cl}"] for o, _ in res)
            yrs = len(book) / 252
            rows.append(dict(policy=name, cost=cl, sharpe=sh(book), ret_pct=100 * book.mean() * 252,
                             t=sh(book) * np.sqrt(yrs), trades_per_year=n / yrs,
                             vol_target_sharpe=sh((book * (book.std() / book.shift(1).rolling(60).std()).clip(upper=5)).dropna())))
    T = pd.DataFrame(rows)
    T.round(3).to_csv(paths.EXT_T / "trade_with_volume.csv", index=False)
    pd.set_option("display.width", 220)
    print("\n" + T.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
