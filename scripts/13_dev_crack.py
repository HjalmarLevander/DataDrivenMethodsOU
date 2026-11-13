"""Stage 13 (extension, development data only; pre-registered R1-R3 in DECISIONS 2026-11-07): the cracks through the verified
moving-centre MCMC and the same engine as the simulations.

Input: data/processed/pair_{G,D}.parquet, CUT AT 2017-12-31 ON LOAD, so validation and test data are never in memory.
Development period 2010-17 (contract histories from 2005 provide the trailing windows). Cost $0.05/bbl round trip.
R1 does a deviation from the contract's own trailing 252-session mean predict its next 20 sessions? Pooled slope in trailing-sd
   units, block bootstrap by contract. A martingale has slope 0; an OU around that mean about -(1 - 2^(-20/h)).
R2 PathMCMC posterior at each month-end on the held contract (window <= 500 sessions): half-life, s, permanent share w, and how
   uncertain today's centre is; plus the constant-centre posterior on 252 sessions.
R3 the E2 policies on the held contract: one bundle per crack, decide at the close, fill at the next close, exit at the opposite
   band / stop 3 s-hat / forced at 5 sessions before the deadline; a new position only after the previous one has closed.
Output: results/extension/tables/dev_r1_slopes.csv, dev_r2_posteriors.csv, dev_r3_backtest.csv, dev_r3_daily.csv
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from project import data, paths
from project.online import LOG2, OnlineOU, PathMCMC
from project.simtrade import Band, path_estimates, path_policies, trade, window_estimates, zscore_estimates

CUT, DEV0, DEV1, C, FWD = pd.Timestamp("2017-12-31"), pd.Timestamp("2010-01-01"), pd.Timestamp("2017-12-31"), 0.05, 20
NEED_LEFT = 1 + FWD + 5                     # as stage 4: execution lag + 20 sessions + 5-session buffer
BAND = Band(C)


def load(kind):
    p = pd.read_parquet(paths.PROCESSED / f"pair_{kind}.parquet")
    p = p[p.date <= CUT].sort_values(["M", "date"]).reset_index(drop=True)
    held = data.held_contracts(p, NEED_LEFT)
    return p, held[(held.index >= DEV0) & (held.index <= DEV1)]


def r1(panel, held, rng, n_boot=2000):
    rows = []
    for M, g in panel.groupby("M"):
        on = np.flatnonzero(g.date.isin(held.index[held.values == M]).values)
        if not len(on):
            continue
        x = g.level.values
        ma, sd = pd.Series(x).rolling(252).mean().values, pd.Series(x).rolling(252).std().values
        rows += [(M, (x[i] - ma[i]) / sd[i], (x[i + FWD] - x[i]) / sd[i]) for i in on if i + FWD < len(x)]
    D = pd.DataFrame(rows, columns=["M", "z", "fwd"])
    slope = lambda d: np.polyfit(d.z, d.fwd, 1)[0]
    groups = [d for _, d in D.groupby("M")]
    boot = [slope(pd.concat([groups[j] for j in rng.integers(0, len(groups), len(groups))])) for _ in range(n_boot)]
    return dict(n_obs=len(D), contracts=len(groups), slope=slope(D), se=np.std(boot),
                ou_h20=-(1 - 2 ** (-FWD / 20)), ou_h40=-(1 - 2 ** (-FWD / 40)), ou_h80=-(1 - 2 ** (-FWD / 80)))


def r2_one(kind, date, M, x):
    rng = np.random.default_rng(int(date.strftime("%Y%m")) * 2 + (kind == "D"))
    xw = x[-500:]
    S = PathMCMC(chains=16, rng=rng)
    th = S.run(xw, iters=3000, warmup=2000, thin=5).reshape(-1, 3)
    h, s, q = th.T
    w = q / (s ** 2 * -np.expm1(-2 * LOG2 / h) + q)
    m, v = S.centre(xw, th[::10])
    est = OnlineOU(1)
    for a, b in zip(x[-252:-1], x[-251:]):
        est.add(np.array([a]), np.array([b]))
    k, _, _ = (d[0] for d in est.draws(4000, rng))
    return dict(spread=kind, date=date, contract=M, window=len(xw), h_median=np.median(h), h_p10=np.quantile(h, .1),
                h_p90=np.quantile(h, .9), p_h_below_20=(h < 20).mean(), s_median=np.median(s), w_median=np.median(w),
                p_w_above_half=(w > .5).mean(), centre_sd_over_s=np.sqrt(v.mean() + m.var()) / np.median(s),
                cost_over_s=C / np.median(s), const_centre_h_median=np.nanmedian(LOG2 / k),
                const_centre_p_no_reversion=np.isnan(k).mean())


def contract_estimates(kind, M, g, held):
    """Daily estimates for one contract from its first held day, each from its own past only."""
    rng = np.random.default_rng(abs(hash((kind, M))) % 2 ** 32)
    x, dates = g.level.values, g.date.values
    on = np.flatnonzero(held.reindex(dates).values == M)
    start, last_held = on[0], on[-1]
    left = np.flatnonzero(g.left.values <= 5)
    last = left[0] if len(left) else len(x) - 1                    # forced exit 5 sessions before the deadline (or the cut)
    wm, ws, _ = window_estimates(x, 252, start, rng)
    zm, zs = zscore_estimates(x, 252)
    nd = 100
    m, v, sd = (np.full((len(x), nd), np.nan) for _ in range(3))
    pm, pv, psd = path_estimates(x[:last_held + 1], 500, start, rng, nd=nd)
    m[:last_held + 1], v[:last_held + 1], sd[:last_held + 1] = pm, pv, psd
    pols = {"z = 2": (dict(mu=zm, h=2 * zs, s=zs), dict(exit_mid=True)), "window plug-in": (dict(mu=wm, h=BAND(ws), s=ws), {})}
    with np.errstate(all="ignore"):
        pols.update({k: (p, {}) for k, p in path_policies(x, m, v, sd, BAND).items()})
    return M, dict(x=x, dates=dates, start=start, last=last, pols=pols)


def backtest(panel, held, est):
    days = pd.DatetimeIndex(sorted(panel.date[(panel.date >= DEV0) & (panel.date <= DEV1)].unique()))
    out, daily_all = [], {}
    for name in next(iter(est.values()))["pols"]:
        free, daily, nets = pd.Timestamp(0), pd.Series(0.0, index=days), []
        for M in sorted(est):                                          # delivery months in calendar order
            e = est[M]
            pol, kw = e["pols"][name]
            ok = (held.reindex(e["dates"]).values == M) & (e["dates"] > free)
            T = len(e["x"])
            gl, gs = ok & pol.get("gl", np.ones(T, bool)), ok & pol.get("gs", np.ones(T, bool))
            pnl, ent, ext, net = trade(e["x"], pol["mu"], pol["h"], pol["s"], gl, gs, C, e["start"], last=e["last"], **kw)
            daily = daily.add(pd.Series(pnl, e["dates"]).reindex(days).fillna(0.0), fill_value=0.0)
            if len(ext):
                free = e["dates"][ext[-1]]
                nets += list(net)
        nets = np.array(nets)
        years = len(days) / 252
        sh = daily.mean() / daily.std() * np.sqrt(252)
        out.append(dict(policy=name, net_total=daily.sum(), net_per_year=daily.sum() / years, sharpe=sh, t=sh * np.sqrt(years),
                        trades=len(nets), net_per_trade=nets.mean() if len(nets) else np.nan,
                        win_rate=(nets > 0).mean() if len(nets) else np.nan))
        daily_all[name] = daily
    return pd.DataFrame(out), pd.DataFrame(daily_all)


if __name__ == "__main__":
    paths.ensure()
    rng = np.random.default_rng(0)
    R1, R2, R3, DAILY = [], [], [], []
    for kind in ("G", "D"):
        panel, held = load(kind)
        assert panel.date.max() <= CUT
        R1.append(dict(spread=kind, **r1(panel, held, rng)))
        anchors = held.groupby(held.index.to_period("M")).tail(1)
        groups = {M: g for M, g in panel.groupby("M")}
        jobs = [(kind, d, M, groups[M].level.values[:np.searchsorted(groups[M].date.values, np.datetime64(d), "right")])
                for d, M in anchors.items()]
        R2 += Parallel(n_jobs=-1)(delayed(r2_one)(*j) for j in jobs)
        est = dict(Parallel(n_jobs=-1)(delayed(contract_estimates)(kind, M, groups[M], held) for M in sorted(set(held.values))))
        table, daily = backtest(panel, held, est)
        R3.append(table.assign(spread=kind))
        DAILY.append(daily.add_prefix(f"{kind}: "))
    R1, R2, R3 = pd.DataFrame(R1), pd.DataFrame(R2), pd.concat(R3)
    DAILY = pd.concat(DAILY, axis=1)
    for name in R3.policy.unique():                                    # both cracks together, one bundle each
        d = DAILY[f"G: {name}"] + DAILY[f"D: {name}"]
        sh = d.mean() / d.std() * np.sqrt(252)
        R3 = pd.concat([R3, pd.DataFrame([dict(spread="both", policy=name, net_total=d.sum(), net_per_year=d.sum() / (len(d) / 252),
                                                sharpe=sh, t=sh * np.sqrt(len(d) / 252))])])
    R1.round(4).to_csv(paths.EXT_T / "dev_r1_slopes.csv", index=False)
    R2.round(4).to_csv(paths.EXT_T / "dev_r2_posteriors.csv", index=False)
    R3.round(4).to_csv(paths.EXT_T / "dev_r3_backtest.csv", index=False)
    DAILY.to_csv(paths.EXT_T / "dev_r3_daily.csv")
    pd.set_option("display.width", 250)
    print("R1 slope of the next-20-session change on the deviation from the trailing 252-session mean (trailing-sd units)\n",
          R1.round(3).to_string(index=False))
    print("\nR2 posteriors at month-ends (median over months)\n",
          R2.groupby("spread")[["window", "h_median", "h_p10", "h_p90", "p_h_below_20", "s_median", "w_median", "p_w_above_half",
                                "centre_sd_over_s", "cost_over_s", "const_centre_h_median", "const_centre_p_no_reversion"]].median().round(3).to_string())
    print("\nR3 development backtest 2010-17, $/bbl per bundle, net of $0.05\n", R3.round(3).to_string(index=False))
