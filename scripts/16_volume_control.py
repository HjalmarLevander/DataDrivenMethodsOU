"""Stage 16 (extension): is the pooled volume loading real, or just volatility clustering?

Stage 15 found a pooled gamma of +1.5 (log q_t = log q0 + gamma z_t, z = standardised log dollar volume), which would say heavy
volume moves the spread's centre permanently. But volume and volatility are strongly correlated, and that model lets only the
PERMANENT variance respond to z -- so ordinary volatility clustering has nowhere else to go and lands in gamma.

The control adds a second loading on the TRANSITORY shock: log v_t = log v0 + delta z_t. Then
  gamma ~= delta  -> volume raises total variance and carries NO permanent-versus-transitory information;
  gamma >> delta  -> volume genuinely shifts the mix towards permanent, which is what the mechanism claims.
Pooled 2-D profile over (gamma, delta) with each pair's (h, s, q0) held at its gamma = 0 posterior median, on a random
subsample of pair-periods (3 million observations is far more than needed). Output: results/extension/tables/volume_control.csv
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
from pairbook import FORM
from project import paths
from project.online import PathMCMC, profile_gamma_delta

G = np.round(np.arange(-0.4, 1.81, 0.2), 2)
Dl = np.round(np.arange(-0.4, 1.81, 0.2), 2)
N_SUB = 1200


def one(s, z, hl, w):
    sd = s.std()
    phi = 2.0 ** (-1.0 / hl)
    v0 = (sd ** 2) * max(1 - phi ** 2, 1e-12)
    q0 = max(w, 1e-8) / max(1 - w, 1e-8) * v0
    p = PathMCMC().hyper(s)
    ll = profile_gamma_delta(s - p["m0"], z, hl, sd, v0, q0, G, Dl)      # centred, so the m0 = 0 prior inside is right
    return ll


def main():
    R, P, Q, mem, gics = run_crsp.load()
    d = pd.read_parquet(ROOT / "data/raw/equity/daily.parquet", columns=["permno", "date", "prc", "vol"])
    d = d[d.date <= "2012-12-31"]
    d["dv"] = d.prc.abs() * d.vol
    DV = d.pivot(index="date", columns="permno", values="dv").astype(float)
    DV.index = pd.to_datetime(DV.index)
    DV = DV.reindex(R.index)
    M = pd.read_csv(ROOT / "experiments/wide_stock_screen/out/pairs.csv")
    M = M.sample(n=min(N_SUB, len(M)), random_state=0)
    dates = R.index
    starts = [np.searchsorted(dates, pd.Timestamp(f"{y}-{m:02d}-01")) for y in range(2003, 2013) for m in (1, 7)]
    jobs = []
    for _, row in M.iterrows():
        f = starts[row.period]
        a, b = int(row.Y), int(row.X)
        seg = R[[a, b]].iloc[f - FORM:f]
        if seg.isna().any().any():
            continue
        li = np.log((1 + seg).cumprod())
        s = (li[a] - row.beta * li[b]).ffill().values
        v = DV[[a, b]].iloc[f - FORM - 60:f]
        zz = np.log(v / v.rolling(60, min_periods=20).median()).iloc[60:]
        z = np.nan_to_num(zz.max(axis=1).values)
        z = (z - z.mean()) / (z.std() + 1e-12)
        if len(z) == len(s):
            jobs.append((s, z, float(row.hl), float(row.w)))
    print(f"{len(jobs)} pair-periods x {len(G)}x{len(Dl)} grid", flush=True)
    LL = np.sum(Parallel(n_jobs=8, verbose=1)(delayed(one)(*j) for j in jobs), axis=0)
    rel = LL - LL.max()
    i, j = np.unravel_index(np.argmax(LL), LL.shape)
    pd.DataFrame(rel, index=[f"gamma={g}" for g in G], columns=[f"delta={d}" for d in Dl]).round(1).to_csv(
        paths.EXT_T / "volume_control.csv")
    print(f"\njoint maximum: gamma = {G[i]:+.1f}, delta = {Dl[j]:+.1f}")
    print(f"  gamma at delta = 0 (the stage-15 model): {G[np.argmax(LL[:, Dl == 0.0])]:+.1f}")
    print(f"  delta at gamma = 0 (volatility clustering only): {Dl[np.argmax(LL[G == 0.0])]:+.1f}")
    print(f"  log-LR of the joint fit over the gamma-only fit: {LL[i, j] - LL[:, Dl == 0.0].max():,.0f}")
    print(f"  log-LR of the joint fit over the delta-only fit:  {LL[i, j] - LL[G == 0.0].max():,.0f}")
    print("\nprofile of gamma with delta free (log-likelihood relative to the joint maximum):")
    for gi, g in enumerate(G):
        if abs(g * 10) % 4 == 0:
            print(f"  gamma {g:+.1f}: {rel[gi].max():10.1f}")


if __name__ == "__main__":
    main()
