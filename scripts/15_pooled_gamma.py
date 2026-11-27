"""Stage 15 (extension): pool the volume loading across pairs.

Stage 14 showed gamma (how much a covariate drives the PERMANENT part of a move) is not identifiable inside one pair's 504-session
window unless the centre drifts by >= 0.15 s a day, and real stock pairs drift about 0.05. But gamma is a property of the market, not
of a pair, so it should be shared. The likelihood separates across pairs, so the pooled profile is cheap:

    total log-likelihood(gamma) = sum over pair-periods of  log p(spread | h_i, s_i, q0_i, gamma)

with each pair's (h_i, s_i, q0_i) held at the posterior medians already estimated at gamma = 0 (`experiments/wide_stock_screen`).
Holding them fixed biases gamma towards zero if they would otherwise adapt, so this is a CONSERVATIVE test for gamma > 0.
A 95% interval comes from the profile likelihood ratio (2 x log-LR = 3.84).

z is the same covariate the trade-level analysis used: standardised log dollar volume, the larger of the two legs, relative to its
trailing 60-session median, so it is causal.
Output: results/extension/tables/pooled_gamma.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path("../experiments/selective_pairs").resolve()))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/selective_pairs"))
from pairbook import FORM
from project import paths
from project.online import LOG2, PathMCMC, _forward_v
import run_crsp

ROOT = Path(__file__).resolve().parents[1]
run_crsp.RAW = ROOT / "data/raw/equity"          # run_crsp uses a path relative to its own folder
load = run_crsp.load

GRID = np.round(np.arange(-0.6, 1.81, 0.1), 2)


def pair_loglik(s, z, hl, w):
    """log-likelihood at each gamma on the grid, with (h, s, q0) fixed at the gamma = 0 posterior medians."""
    sd = s.std()
    phi = 2.0 ** (-1.0 / hl)
    sig_d = sd * np.sqrt(max(1 - phi ** 2, 1e-12))
    q0 = max(w, 1e-8) / max(1 - w, 1e-8) * sig_d ** 2
    p = PathMCMC().hyper(s)
    out = np.empty(len(GRID))
    for i, g in enumerate(GRID):
        qv = q0 * np.exp(g * z)
        out[i] = _forward_v(s, hl, sd, qv, p["m0"], p["tau"] ** 2)[0]
    return out


def main():
    R, P, Q, mem, gics = load()
    d = pd.read_parquet(ROOT / "data/raw/equity/daily.parquet", columns=["permno", "date", "prc", "vol"])
    d = d[d.date <= "2012-12-31"]
    d["dv"] = d.prc.abs() * d.vol
    DV = d.pivot(index="date", columns="permno", values="dv").astype(float)
    DV.index = pd.to_datetime(DV.index)
    DV = DV.reindex(R.index)
    M = pd.read_csv(ROOT / "experiments/wide_stock_screen/out/pairs.csv")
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
        z = (z - z.mean()) / (z.std() + 1e-12)                     # standardised within the window
        if len(z) != len(s):
            continue
        jobs.append((s, z, float(row.hl), float(row.w)))
    print(f"{len(jobs)} pair-periods", flush=True)
    LL = np.array(Parallel(n_jobs=8, verbose=1)(delayed(pair_loglik)(*j) for j in jobs))
    tot = LL.sum(0) - LL.sum(0).max()
    best = GRID[np.argmax(tot)]
    inside = GRID[2 * tot >= -3.84]
    per = GRID[np.argmax(LL, axis=1)]
    out = pd.DataFrame(dict(gamma=GRID, total_log_lr=tot))
    out.to_csv(paths.EXT_T / "pooled_gamma.csv", index=False)
    print(f"\npooled gamma = {best:+.2f}, 95% profile interval [{inside.min():+.2f}, {inside.max():+.2f}]")
    print(f"log-likelihood gain over gamma = 0: {tot[np.argmax(tot)] - tot[GRID == 0][0]:.1f} "
          f"(a chi-square(1) of 3.84/2 = 1.92 is the 5% bar)")
    print(f"per-pair best gamma: median {np.median(per):+.2f}, share positive {100*(per > 0).mean():.0f}% of {len(per)} pairs")
    print("\nprofile (log-likelihood relative to its maximum):")
    for g, t in zip(GRID, tot):
        if abs(g * 10) % 2 == 0:
            print(f"  gamma {g:+.1f}: {t:9.1f}{'   <- maximum' if g == best else ''}")


if __name__ == "__main__":
    main()
