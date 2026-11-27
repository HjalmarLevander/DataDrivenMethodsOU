"""Stage 11 (extension, simulation; pre-registered E2 in DECISIONS 2026-11-07): does modelling a moving centre, or gating on its
posterior, help a Bertram trader when the centre really moves? Past data only, fills at the next close.

Half-life 20, s = 1, 100 paths of 2500 days per world, trading days 500-2499. Worlds: fixed centre; drift sqrt(q) = 0.03 and 0.1 per
day; jumps of +-2 s every 300 days on average; random walk (no reversion; daily sd of the half-life-20 OU).
Policies: oracle (true centre and s); z = 2 on 252 days (exit at the mean); 252-day window plug-in (constant centre); PathMCMC plug-in
(500-day window, theta refit every 20 days, today's centre filtered daily); PathMCMC gate p0 0.8 / 0.9. Costs c/s 0.1 and 0.02.
Output: results/extension/tables/moving_centre_trading.csv (per path), moving_centre_trading_summary.csv
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from project import paths
from project.simtrade import Band, path_estimates, path_policies, run_policy, stats, window_estimates, zscore_estimates

HL, NP, T, START, COSTS = 20, 100, 2500, 500, (0.1, 0.02)
WORLDS = ("fixed", "drift 0.03", "drift 0.1", "jumps", "random walk")
BANDS = {c: Band(c) for c in COSTS}


def world(name, rng):
    phi = np.exp(-np.log(2) / HL)
    if name == "random walk":
        return np.cumsum(rng.normal(0, np.sqrt(1 - phi ** 2), T)), np.full(T, np.nan)
    mu = {"fixed": np.zeros(T), "drift 0.03": np.cumsum(rng.normal(0, .03, T)), "drift 0.1": np.cumsum(rng.normal(0, .1, T)),
          "jumps": np.cumsum((rng.random(T) < 1 / 300) * rng.choice([-2.0, 2.0], T))}[name]
    y = np.empty(T)
    y[0] = rng.standard_normal()
    for t in range(1, T):
        y[t] = phi * y[t - 1] + np.sqrt(1 - phi ** 2) * rng.standard_normal()
    return mu + y, mu


def one(name, path):
    rng = np.random.default_rng(1000 * WORLDS.index(name) + path)
    x, mu_true = world(name, rng)
    wm, ws, _ = window_estimates(x, 252, START, rng)
    zm, zs = zscore_estimates(x, 252)
    m, v, sd = path_estimates(x, 500, START, rng)
    days = slice(START, T)
    centre = dict(rmse_window=np.sqrt(np.nanmean((wm[days] - mu_true[days]) ** 2)),
                  rmse_path=np.sqrt(np.mean((m[days].mean(1) - mu_true[days]) ** 2)))
    mix_sd = np.sqrt(v[days].mean(1) + m[days].var(1))
    centre["cover90_path"] = np.mean(np.abs(m[days].mean(1) - mu_true[days]) <= 1.645 * mix_sd)
    centre["centre_sd_path"] = np.median(mix_sd)
    rows = []
    for c in COSTS:
        band = BANDS[c]
        pols = {"z = 2": (dict(mu=zm, h=2 * zs, s=zs), dict(exit_mid=True)),
                "window plug-in": (dict(mu=wm, h=band(ws), s=ws), {})}
        if name != "random walk":
            pols["oracle"] = (dict(mu=mu_true, h=band(np.ones(T)), s=np.ones(T)), {})
        pols.update({k: (p, {}) for k, p in path_policies(x, m, v, sd, band).items()})
        for k, (pol, kw) in pols.items():
            pnl, ent, ext, net = run_policy(x, pol, c, START, **kw)
            rows.append(dict(world=name, cost=c, policy=k, path=path, **stats(pnl, START, len(net)),
                             net_per_trade=net.mean() if len(net) else np.nan, **centre))
    return rows


if __name__ == "__main__":
    paths.ensure()
    D = pd.DataFrame([r for rs in Parallel(n_jobs=-1)(delayed(one)(w, p) for w in WORLDS for p in range(NP)) for r in rs])
    D.to_csv(paths.EXT_T / "moving_centre_trading.csv", index=False)
    key = ["world", "cost", "path"]
    ref = D[D.policy == "PathMCMC plug-in"].set_index(key).sharpe
    rows = []
    for (w, c, k), g in D.groupby(["world", "cost", "policy"], sort=False):
        d = g.set_index(key).sharpe - ref.loc[g.set_index(key).index]
        rows.append(dict(world=w, cost=c, policy=k, sharpe=g.sharpe.median(), pnl_per_year=g.pnl_per_year.mean(),
                         share_losing=(g.pnl_per_year < 0).mean(), trades_per_year=g.trades_per_year.mean(),
                         net_per_trade=g.net_per_trade.mean(), d_sharpe_vs_path_plugin=d.mean(), z=d.mean() / (d.std() / np.sqrt(len(d)))))
    S = pd.DataFrame(rows)
    S.round(3).to_csv(paths.EXT_T / "moving_centre_trading_summary.csv", index=False)
    pd.set_option("display.width", 250)
    for c in COSTS:
        print(f"\ncost c/s = {c}")
        print(S[S.cost == c].pivot_table(index="policy", columns="world", values="sharpe", sort=False).round(2).to_string())
        print("P&L per year (s units)")
        print(S[S.cost == c].pivot_table(index="policy", columns="world", values="pnl_per_year", sort=False).round(2).to_string())
        print("paired Sharpe difference vs PathMCMC plug-in, z")
        print(S[S.cost == c].pivot_table(index="policy", columns="world", values="z", sort=False).round(1).to_string())
        print("trades per year")
        print(S[S.cost == c].pivot_table(index="policy", columns="world", values="trades_per_year", sort=False).round(1).to_string())
    C = D[D.cost == COSTS[0]].groupby("world", sort=False)[["rmse_window", "rmse_path", "cover90_path", "centre_sd_path"]].median()
    print("\ncentre tracking (median over paths)\n", C.round(3).to_string())
