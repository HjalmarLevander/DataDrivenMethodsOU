"""Stage 10 (extension, simulation; pre-registered E1 + E4 in DECISIONS 2026-11-07): which execution and holding choices
matter for Bertram bands on a true OU, and what a live track record looks like.

Constant OU, s = 1, half-lives 5-80, costs c/s 0.02 / 0.1 / 0.3; 100 paths of 2500 days, trading days 500-2499.
Estimators: oracle (true centre and s), 252- and 504-day window posteriors (OnlineOU). Base rule: max-Sharpe band, fill at the next
close, exit at the opposite band frozen at entry, stop 3 s-hat beyond the band, no time cap. Variants change one thing.
Output: results/extension/tables/execution_map.csv (per path), execution_summary.csv, live_expectations.csv
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from project import paths
from project.simtrade import Band, run_policy, stats, window_estimates

HL, COSTS, NP, T, START = (5, 10, 20, 40, 80), (0.02, 0.1, 0.3), 100, 2500, 500
VARIANTS = {"base": {}, "same close": dict(delay=0), "cap 20": dict(cap=20), "exit at centre": dict(exit_mid=True),
            "max-return band": {}, "moving exits": dict(moving=True)}
BANDS = {c: (Band(c), Band(c, "return")) for c in COSTS}


def ou(hl, rng):
    phi = np.exp(-np.log(2) / hl)
    x = np.empty(T)
    x[0] = rng.standard_normal()
    e = rng.standard_normal(T) * np.sqrt(1 - phi ** 2)
    for t in range(1, T):
        x[t] = phi * x[t - 1] + e[t]
    return x


def one(hl, path):
    rng = np.random.default_rng(10_000 * hl + path)
    x = ou(hl, rng)
    est = {"oracle": (np.zeros(T), np.ones(T))}
    for W in (252, 504):
        mu, s, _ = window_estimates(x, W, START, rng)
        est[f"window {W}"] = (mu, s)
    rows = []
    for c in COSTS:
        for name, (mu, s) in est.items():
            for v, kw in VARIANTS.items():
                band = BANDS[c][1] if v == "max-return band" else BANDS[c][0]
                pnl, ent, ext, net = run_policy(x, dict(mu=mu, h=band(s), s=s), c, START, **kw)
                r = dict(half_life=hl, cost=c, estimator=name, variant=v, path=path, **stats(pnl, START, len(net)),
                         win_rate=(net > 0).mean() if len(net) else np.nan)
                if v == "base":                                   # E4: the track record a trader would see
                    years = pnl[START:START + 7 * 252].reshape(7, 252).sum(1)
                    r.update(losing_years=(years < 0).mean(), worst_year=years.min())
                rows.append(r)
    return rows


if __name__ == "__main__":
    paths.ensure()
    D = pd.DataFrame([r for rs in Parallel(n_jobs=-1)(delayed(one)(h, p) for h in HL for p in range(NP)) for r in rs])
    D.to_csv(paths.EXT_T / "execution_map.csv", index=False)
    key = ["half_life", "cost", "estimator", "path"]
    base = D[D.variant == "base"].set_index(key)
    rows = []
    for (h, c, e, v), g in D.groupby(["half_life", "cost", "estimator", "variant"]):
        d = g.set_index(key).sharpe - base.sharpe.loc[g.set_index(key).index]
        orc = D[(D.half_life == h) & (D.cost == c) & (D.estimator == "oracle") & (D.variant == "base")].pnl_per_year.mean()
        rows.append(dict(half_life=h, cost=c, estimator=e, variant=v, sharpe=g.sharpe.median(), pnl_per_year=g.pnl_per_year.mean(),
                         pct_of_oracle_pnl=100 * g.pnl_per_year.mean() / orc if orc > 0 else np.nan, share_losing=(g.pnl_per_year < 0).mean(),
                         trades_per_year=g.trades_per_year.mean(), d_sharpe_vs_base=d.mean(), se=d.std() / np.sqrt(len(d))))
    S = pd.DataFrame(rows)
    S.round(3).to_csv(paths.EXT_T / "execution_summary.csv", index=False)
    b = D[D.variant == "base"]
    L = b.assign(dd_in_sd=b.max_drawdown / b.ann_sd).groupby(["half_life", "cost", "estimator"]).agg(
        sharpe=("sharpe", "median"), sharpe_p10=("sharpe", lambda v: v.quantile(.1)), sharpe_p90=("sharpe", lambda v: v.quantile(.9)),
        losing_years=("losing_years", "mean"), maxdd_in_annual_sd=("dd_in_sd", "median"), maxdd_p90=("dd_in_sd", lambda v: v.quantile(.9)))
    L["years_to_t2"] = (2 / L.sharpe.clip(lower=1e-3)) ** 2
    L.round(3).to_csv(paths.EXT_T / "live_expectations.csv")
    pd.set_option("display.width", 250)
    for c in COSTS:
        print(f"\nSharpe (median over paths), cost c/s = {c}")
        print(S[S.cost == c].pivot_table(index=["estimator", "half_life"], columns="variant", values="sharpe").round(2).to_string())
        print("paired Sharpe difference vs base / SE")
        t = S[S.cost == c].assign(z=lambda d: d.d_sharpe_vs_base / d.se.replace(0, np.nan))
        print(t.pivot_table(index=["estimator", "half_life"], columns="variant", values="z").round(1).to_string())
    print("\nLive expectations (base rule, next close)\n", L.round(2).to_string())
