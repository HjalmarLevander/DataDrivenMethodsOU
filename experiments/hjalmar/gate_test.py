"""Step 2: does gating NEW legs on the posterior of the net rate beat the proposal's NSR(m*) gate, a volatility
control, and the same gate at the wrong time?  Thresholds are set on validation paths (pooled over scenarios, so the
absolute level counts), then every gate runs once on fresh test paths.  Fits are cached, so all gates share posteriors.
Control = the gate's own pass/fail series circularly shifted: identical pass rate and persistence, wrong timing.
Thresholds are pooled over SC only; the breakdown scenarios (BD) are test-only, so the gate has never seen one."""
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import mannwhitneyu

from ouspread.backtest import BacktestConfig, run_backtest, summarize
from ouspread.models.base import Estimator
from ouspread.models.registry import create
from ouspread.rules import STATS, BertramRule
from ouspread.simulate import scenarios

SC = ["constant", "kappa_break", "observation_noise", "random_walk"]
BD = ["breakdown_mild", "breakdown", "breakdown_hard"]     # reversion ends at day 500 and the spread drifts
ALL = SC + BD
CFG = BacktestConfig(window=252, refit_every=10, cost=0.003, n_draws=300)
SIZE_SIGMA = float(os.environ.get("SIZE_SIGMA", 0))          # >0: every path is rescaled by exp(SIZE_SIGMA * z), so spreads differ in size
N, V, T, FRACS, SHIFTS, MODELS = 1000, 12, 24, (0.3, 0.5, 0.7), 3, ("mle", "kgrid0", "kgrid")


class Cached(Estimator):
    """Fit each window once and remember the posteriors in refit order."""
    def __init__(self, est): super().__init__(est.n_draws); self.est, self.name, self.memo, self.order = est, est.name, {}, []
    def fit(self, y, rng):
        k = y.tobytes()
        if k not in self.memo: self.memo[k] = self.est.fit(y, rng); self.order.append(self.memo[k])
        return self.memo[k]


class Mask:
    """A gate given as one boolean per refit date."""
    def __init__(self, idx, ok): self.idx, self.ok = idx, ok
    def __call__(self, p, c): return self.ok[self.idx[id(p)]]


def prepare(sc, seed, model):
    rng = np.random.default_rng(seed)
    y, est = scenarios.get(sc)(N, rng).y, Cached(create(model, n_draws=300))
    y = y * np.exp(SIZE_SIGMA * rng.standard_normal())            # OU is scale-equivariant: the same path, just bigger or smaller
    base = run_backtest(y, est, BertramRule(), CFG, np.random.default_rng(0))       # ungated; posteriors are rule-independent
    return y, est, base, np.array([[f(p, CFG.cost) for f in STATS.values()] for p in est.order])


def validate(sc, seed, model): return sc, prepare(sc, seed, model)[3]


def detect(ok):
    """Days from the midpoint until the gate has been shut 3 refits in a row (nan = never), and how often it was shut before."""
    jb = -(-(N // 2 - CFG.window) // CFG.refit_every)
    c = ~ok
    run = c[jb:-2] & c[jb + 1:-1] & c[jb + 2:]
    return dict(closed_pre=c[:jb].mean(), delay=CFG.window + CFG.refit_every * (jb + run.argmax()) - N // 2 if run.any() else np.nan)


def test(sc, seed, model, thr):
    y, est, base, vals = prepare(sc, seed, model)
    idx, rng = {id(p): j for j, p in enumerate(est.order)}, np.random.default_rng(seed)

    def row(g, f, rs, **kw):
        s = [summarize(r) for r in rs]
        return dict(model=model, scenario=sc, seed=seed, gate=g, frac=f, pnl=np.mean([x["total_pnl"] for x in s]), sharpe=np.mean([x["sharpe"] for x in s]),
                    mdd=np.mean([x["max_drawdown"] for x in s]), trades=np.mean([x["n_trades"] for x in s]),
                    pre=np.mean([r.pnl[r.dates < N // 2].sum() for r in rs]), post=np.mean([r.pnl[r.dates >= N // 2].sum() for r in rs]), **kw)

    rows = [row("none", 0, [base])]
    for f in FRACS:
        for k, name in enumerate(STATS):
            ok = vals[:, k] >= thr[f][k]
            run = lambda m: run_backtest(y, est, BertramRule(gate=Mask(idx, m), name=name), CFG, np.random.default_rng(0))
            rows.append(row(name, f, [run(ok)], pass_=ok.mean(), **detect(ok)))
            rows.append(row("ctl|" + name, f, [run(np.roll(ok, int(rng.integers(len(ok) // 4, 3 * len(ok) // 4)))) for _ in range(SHIFTS)]))
    return rows


def mz(x):
    """mean change in % and its paired z, as a table cell"""
    se = x.std(ddof=1) / np.sqrt(len(x))
    return f"{100 * x.mean():+.2f} ({x.mean() / se if se > 0 else 0:+.1f})"


def auc(a, b): return mannwhitneyu(a, b).statistic / (len(a) * len(b))


def main():
    rows, aucs = [], {}
    for model in MODELS:
        val = {sc: np.vstack([v for s, v in Parallel(n_jobs=-1)(delayed(validate)(sc, 1000 + i, model) for i in range(V))]) for sc in SC}
        pooled = np.vstack(list(val.values()))
        thr = {f: np.quantile(pooled, 1 - f, axis=0) for f in FRACS}
        aucs[model] = {pair: [auc(val[a][:, k], val["random_walk"][:, k]) for k in range(len(STATS))] for pair, a in (("OU", "constant"), ("noisy OU", "observation_noise"), ("kappa break", "kappa_break"))}
        rows += [r for rs in Parallel(n_jobs=-1)(delayed(test)(sc, 2000 + i, model, thr) for sc in ALL for i in range(T)) for r in rs]
        print(f"[{model} done]", flush=True)

    df, key = pd.DataFrame(rows), ["model", "scenario", "seed"]
    df = df.join(df[df.gate == "none"].set_index(key)[["pnl", "mdd", "pre", "post"]].add_suffix("0"), on=key)
    ctl = df[df.gate.str.startswith("ctl|")].assign(gate=lambda d: d.gate.str[4:]).set_index(key + ["gate", "frac"]).pnl.rename("pnl_ctl")
    df = df.join(ctl, on=key + ["gate", "frac"])
    df["d_pnl"], df["d_ctl"], df["d_mdd"], df["d_pre"], df["d_post"] = df.pnl - df.pnl0, df.pnl - df.pnl_ctl, df.mdd - df.mdd0, df.pre - df.pre0, df.post - df.post0
    out = Path("results") / f"{datetime.now():%Y%m%d}_gate_test"; out.mkdir(parents=True, exist_ok=True); df.to_csv(out / "rows.csv", index=False)

    g = df[df.gate.isin(STATS)]
    tab = lambda col, model, f: g[(g.model == model) & (g.frac == f)].pivot_table(index="gate", columns="scenario", values=col, aggfunc=mz)[ALL]
    pd.options.display.width = 200
    print("\nAUC: does the statistic rank true-OU windows above random-walk windows? (0.5 = no information)")
    for model in MODELS: print(f"  {model:7s}", {p: dict(zip(STATS, np.round(a, 2))) for p, a in aucs[model].items()})
    print("\nUngated baseline per scenario (mean over test paths):")
    print(df[(df.gate == "none") & (df.model == "kgrid")].groupby("scenario")[["pnl", "pre", "post", "sharpe", "mdd", "trades"]].mean().loc[ALL].round(3).to_string())
    for f in FRACS[1:2]:
        print(f"\n=== kgrid, gates pass {f:.0%} of refit dates (pooled).  Cells: mean change in total PnL, % of notional (z) ===")
        print("\nvs NO GATE:\n" + tab("d_pnl", "kgrid", f).to_string()); print("\nvs SAME GATE AT THE WRONG TIME:\n" + tab("d_ctl", "kgrid", f).to_string())
        print("\nchange in max drawdown vs no gate (negative = shallower):\n" + tab("d_mdd", "kgrid", f).to_string())
        print("\ntrades kept:\n" + g[(g.model == "kgrid") & (g.frac == f)].pivot_table(index="gate", columns="scenario", values="trades").loc[:, ALL].round(1).to_string())
    print("\nSAME rate_q20 gate under each estimator (vs no gate; 50% pass):")
    for model in MODELS: print(f"  {model:7s}", " | ".join(f"{sc[:9]} {tab('d_pnl', model, .5).loc['rate_q20', sc]}" for sc in ["random_walk"] + BD))
    print("\n=== BREAKDOWN (spread stops reverting at day 500 and drifts; thresholds never saw one). kgrid, 50% pass ===")
    print("ungated, % of notional:\n" + (100 * df[(df.model == "kgrid") & (df.gate == "none") & df.scenario.isin(BD)].groupby("scenario")[["pre", "post"]].mean().loc[BD]).round(1).to_string())
    b = g[(g.model == "kgrid") & (g.frac == .5) & g.scenario.isin(BD)]
    print("\nchange vs no gate, % of notional (z):  before = what false alarms cost, after = what the gate saves\n" + b.groupby(["scenario", "gate"]).agg(
        before=("d_pre", mz), after=("d_post", mz), net=("d_pnl", mz), delay_days=("delay", "median"), never_caught=("delay", lambda x: x.isna().mean()), shut_before=("closed_pre", "mean")).round(2).to_string())
    print("\nBreak-even share of such spreads in the universe for each gate to pay (50% pass, kgrid):")
    d = g[(g.model == "kgrid") & (g.frac == .5)].groupby(["gate", "scenario"]).d_pnl.mean().unstack()
    for gate_, r in d.iterrows():
        ou = r[["constant", "kappa_break", "observation_noise"]].mean()
        print(f"  {gate_:10s} costs {100 * ou:+.2f} on OU;", "; ".join(f"{sc}: {100 * r[sc]:+.2f} -> " + (f"pays above {ou / (ou - r[sc]):.0%}" if r[sc] > 0 > ou else "never" if r[sc] <= 0 else "always") for sc in ["random_walk"] + BD))


if __name__ == "__main__":
    main()
