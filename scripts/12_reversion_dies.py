"""Stage 12 (extension, simulation; pre-registered E3 in DECISIONS 2026-11-07): the spread stops reverting. What does each policy
lose, and which kill switch notices?

Break world: OU half-life 10, s = 1 for days 0-1499, then a random walk with the same daily shock sd. Control: OU throughout.
100 paths each, 3000 days, trading days 500-2999, c/s = 0.1, max-Sharpe band, fills at the next close.
Policies: oracle (true parameters; knows when reversion ends); 252-day window plug-in; the plug-in with kill switches
  K1 stand aside while the window posterior P(half-life > 60) > 0.5;
  K2 stand aside while the last 10 shadow trades (the plug-in's own, paper-traded) net < 0;
  K3 stop for good once the drawdown exceeds twice the annualised P&L sd of the first 252 trading days;
PathMCMC plug-in and gate 0.8 (500-day window).
Output: results/extension/tables/reversion_dies.csv (per path), reversion_dies_summary.csv
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from project import paths
from project.simtrade import Band, path_estimates, path_policies, run_policy, window_estimates

HL, NP, T, START, BREAK, C = 10, 100, 3000, 500, 1500, 0.1
BAND = Band(C)


def series(broken, rng):
    phi = np.exp(-np.log(2) / HL)
    e = rng.standard_normal(T) * np.sqrt(1 - phi ** 2)
    x = np.empty(T)
    x[0] = rng.standard_normal()
    for t in range(1, T):
        x[t] = (x[t - 1] if broken and t >= BREAK else phi * x[t - 1]) + e[t]
    return x


def k2_mask(ext, net, n_last=10):
    """True on days when the last n_last completed shadow trades (exit fill day <= t) net < 0."""
    mask = np.zeros(T, bool)
    for i in range(n_last - 1, len(net)):
        end = ext[i + 1] if i + 1 < len(net) else T
        mask[ext[i]:end] = net[i - n_last + 1:i + 1].sum() < 0
    return mask


def k3_mask(pnl):
    eq = np.cumsum(pnl[START:])
    sd = pnl[START:START + 252].std() * np.sqrt(252)
    dd = np.maximum.accumulate(eq) - eq
    hit = np.flatnonzero(dd > 2 * sd)
    mask = np.zeros(T, bool)
    if len(hit):
        mask[START + hit[0] + 1:] = True
    return mask


def one(broken, path):
    rng = np.random.default_rng(50_000 * broken + path)
    x = series(broken, rng)
    wm, ws, slow = window_estimates(x, 252, START, rng)
    m, v, sd = path_estimates(x, 500, START, rng)
    base = dict(mu=wm, h=BAND(ws), s=ws)
    pnl0, ent0, ext0, net0 = run_policy(x, base, C, START)
    masks = {"K1 posterior": slow > 0.5, "K2 shadow P&L": k2_mask(ext0, net0), "K3 drawdown stop": k3_mask(pnl0)}
    pols = {"window plug-in": base}
    for k, mk in masks.items():
        pols[k] = dict(base, gl=~mk, gs=~mk)
    ora_ok = np.ones(T, bool) if not broken else (np.arange(T) < BREAK)
    pols["oracle"] = dict(mu=np.zeros(T), h=BAND(np.ones(T)), s=np.ones(T), gl=ora_ok, gs=ora_ok)
    pols.update({k: p for k, p in path_policies(x, m, v, sd, BAND, p0s=(0.8,)).items()})
    rows = []
    for k, pol in pols.items():
        pnl = run_policy(x, pol, C, START)[0]
        d = pnl[START:]
        sd_ = d.std() * np.sqrt(252)
        aside = masks.get(k, np.zeros(T, bool))
        after = np.flatnonzero(aside[BREAK:])
        rows.append(dict(world="break" if broken else "control", policy=k, path=path, sharpe=d.mean() * 252 / sd_ if sd_ > 0 else np.nan,
                         pnl_before=pnl[START:BREAK].sum(), pnl_after=pnl[BREAK:].sum(),
                         aside_share_before=aside[START:BREAK].mean(), aside_share_after=aside[BREAK:].mean(),
                         days_to_aside=after[0] if len(after) else np.nan))
    return rows


if __name__ == "__main__":
    paths.ensure()
    D = pd.DataFrame([r for rs in Parallel(n_jobs=-1)(delayed(one)(b, p) for b in (0, 1) for p in range(NP)) for r in rs])
    D.to_csv(paths.EXT_T / "reversion_dies.csv", index=False)
    S = D.groupby(["world", "policy"], sort=False).agg(
        sharpe=("sharpe", "median"), pnl_before=("pnl_before", "mean"), pnl_after=("pnl_after", "mean"),
        pnl_after_se=("pnl_after", lambda v: v.std() / np.sqrt(len(v))), aside_before=("aside_share_before", "mean"),
        aside_after=("aside_share_after", "mean"), days_to_aside=("days_to_aside", "median"),
        never_aside=("days_to_aside", lambda v: v.isna().mean()))
    S.round(3).to_csv(paths.EXT_T / "reversion_dies_summary.csv")
    pd.set_option("display.width", 250)
    print(S.round(2).to_string())
