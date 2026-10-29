"""Follow-up to gate_test.  An ENTRY gate cannot touch a leg that is already open, and in a breakdown the strategy is in the market
every day after the break.  So: let the gate CLOSE open legs.  Sweeps how lenient the gate is (share of pooled windows it passes), compares
the rate gate with the NSR and volatility controls head to head, and includes a plain stop at 3 s for reference.  Same scenarios, seeds, thresholds."""
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from gate_test import ALL, BD, CFG, N, SC, SIZE_SIGMA, T, V, Mask, mz, prepare, validate
from ouspread.backtest import run_backtest, summarize
from ouspread.rules import STATS, BertramRule

FR, GATES, OU = (0.5, 0.7, 0.8, 0.9, 0.95), ("rate_q20", "kappa_q20", "nsr", "vol"), ["constant", "kappa_break", "observation_noise"]


def test(sc, seed, thr):
    y, est, base, vals = prepare(sc, seed, "kgrid")
    idx = {id(p): j for j, p in enumerate(est.order)}
    row = lambda v, f, r: dict(scenario=sc, seed=seed, gate=v, frac=f, pnl=r.pnl.sum(), mdd=summarize(r)["max_drawdown"], pre=r.pnl[r.dates < N // 2].sum(), post=r.pnl[r.dates >= N // 2].sum(),
                               exits=sum(x.endswith("_exit") for x in r.reason), legs=r.reason.count("switch"), stops=r.reason.count("stop"))
    rows = [row("none", 0, base), row("stop", 0, run_backtest(y, est, BertramRule(stop=3.0), CFG, np.random.default_rng(0)))]
    for f in FR:
        for g in GATES:
            k = list(STATS).index(g)
            rows.append(row(g, f, run_backtest(y, est, BertramRule(gate=Mask(idx, vals[:, k] >= thr[f][k]), name=g, close=True), CFG, np.random.default_rng(0))))
    return rows


def main():
    pooled = np.vstack([np.vstack([v for s, v in Parallel(n_jobs=-1)(delayed(validate)(sc, 1000 + i, "kgrid") for i in range(V))]) for sc in SC])
    thr = {f: np.quantile(pooled, 1 - f, axis=0) for f in FR}
    df, key = pd.DataFrame([r for rs in Parallel(n_jobs=-1)(delayed(test)(sc, 2000 + i, thr) for sc in ALL for i in range(T)) for r in rs]), ["scenario", "seed"]
    df = df.join(df[df.gate == "none"].set_index(key)[["pnl", "mdd", "pre", "post"]].add_suffix("0"), on=key)
    for c in ("pnl", "mdd", "pre", "post"): df["d_" + c] = df[c] - df[c + "0"]
    out = Path("results") / f"{datetime.now():%Y%m%d}_exit_test{f'_size{SIZE_SIGMA}' if SIZE_SIGMA else ''}"; out.mkdir(parents=True, exist_ok=True); df.to_csv(out / "rows.csv", index=False)

    pd.options.display.width = 220
    g = df[df.gate.isin(GATES)]
    wide = lambda col, d=g, agg=mz: d.pivot_table(index=["gate", "frac"], columns="scenario", values=col, aggfunc=agg)[ALL]
    print("plain stop at 3 s, no gate (change vs nothing, % of notional (z)):\n" + df[df.gate == "stop"].pivot_table(index="gate", columns="scenario", values="d_pnl", aggfunc=mz)[ALL].to_string())
    print("\nchange in PnL vs no gate, % of notional (z); gate CLOSES open legs; frac = share of pooled windows the gate passes:\n" + wide("d_pnl").to_string())
    print("\nchange in max drawdown vs no gate, % of notional (z):\n" + wide("d_mdd").to_string())
    print("\nlegs closed mid-way by the gate, per path:\n" + wide("exits", agg="mean").round(2).to_string())
    m = g.pivot_table(index=["scenario", "seed", "frac"], columns="gate", values="pnl")
    for a, b in (("rate_q20", "vol"), ("kappa_q20", "vol"), ("kappa_q20", "rate_q20"), ("kappa_q20", "nsr")):
        print(f"\nHEAD TO HEAD: {a} minus {b} gate, same paths, % of notional (paired z):\n" + (m[a] - m[b]).rename("d").reset_index().pivot_table(index="frac", columns="scenario", values="d", aggfunc=mz)[ALL].to_string())
    print("\nBreak-even share of breakdown spreads for the gate to pay (OU cost = mean over constant, kappa_break, observation_noise); never = saves nothing:")
    d = g.groupby(["gate", "frac", "scenario"]).d_pnl.mean().unstack()
    for (gate_, f), r in d.iterrows():
        ou = r[OU].mean()
        print(f"  {gate_:9s} {f:.2f}: OU {100 * ou:+6.2f};  " + "  ".join(f"{sc[10:] or 'base':5s} {100 * r[sc]:+6.2f} -> " + (f"{ou / (ou - r[sc]):4.0%}" if r[sc] > 0 > ou else "never" if r[sc] <= 0 else "any ") for sc in BD))


if __name__ == "__main__":
    main()
