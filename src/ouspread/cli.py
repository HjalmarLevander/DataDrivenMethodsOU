"""Command line entry point:  python -m ouspread <command>

Commands
--------
    simulate    run the synthetic study (the main thing)
    scenarios   list available scenarios
    models      list registered models
    check       run the data-validation battery on a CSV
    proposal    the proposal's market test on fixed crack-spread pairs (--period dev | val | test)
    calibrate   the proposal's simulation study of posterior calibration (H1)

Results are written to results/<timestamp>_<label>/ with the full config, so a
run can be reproduced from its own output directory. Do not report a number
that does not have such a directory behind it.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "results"


def _cmd_simulate(args: argparse.Namespace) -> int:
    from .backtest.engine import BacktestConfig
    from .rules import BertramRule, ZScoreRule, gate
    from .simulate.study import StudyConfig, aggregate, run_study

    rules = {
        "zscore2": ZScoreRule(entry=2.0, exit_=0.0),
        "bertram": BertramRule(),
        "bertram_nsr": BertramRule(quantile=args.quantile, gate=gate("nsr", -args.nsr_cap), name="nsr"),
    }
    cfg = StudyConfig(
        n_steps=args.steps, n_paths=args.paths, seed=args.seed,
        scenarios=tuple(args.scenarios), models=tuple(args.models),
        backtest=BacktestConfig(window=args.window, refit_every=args.refit_every,
                                cost=args.cost, n_draws=args.draws),
    )

    print(f"scenarios : {', '.join(cfg.scenarios)}")
    print(f"models    : {', '.join(cfg.models)}")
    print(f"rules     : {', '.join(rules)}")
    print(f"paths     : {cfg.n_paths} x {cfg.n_steps} steps,  seed {cfg.seed}\n")

    rows = run_study(cfg, rules)
    if not rows:
        print("no results -- are the selected models implemented?")
        return 1
    agg = aggregate(rows)

    out = RESULTS_DIR / f"{datetime.now():%Y%m%d_%H%M%S}_{args.label}"
    out.mkdir(parents=True, exist_ok=True)
    _write_csv(out / "rows.csv", rows)
    _write_csv(out / "summary.csv", agg)
    (out / "config.json").write_text(json.dumps(
        {"study": {k: str(v) for k, v in cfg.__dict__.items()},
         "rules": list(rules), "argv": sys.argv}, indent=2))

    _print_table(agg)
    print(f"\nwritten to {out.relative_to(REPO_ROOT)}")
    return 0


def _cmd_scenarios(_: argparse.Namespace) -> int:
    from .simulate import scenarios
    for name in scenarios.available():
        print(f"  {name:20s} {scenarios.get(name).description}")
    return 0


def _cmd_models(_: argparse.Namespace) -> int:
    from .models.registry import available, create
    for name in available():
        try:
            create(name, n_draws=50).fit(np.random.default_rng(0).normal(size=40), np.random.default_rng(0))
            status = "ready"
        except NotImplementedError:
            status = "STUB -- not implemented"
        except Exception:
            status = "ready"
        print(f"  {name:20s} {status}")
    return 0


def _cmd_signal(args: argparse.Namespace) -> int:
    """Point Bertram's rule at one spread level and print what he would say."""
    from .core.bertram import bertram_signal
    r = bertram_signal(args.x, args.s, args.cost, kappa=args.kappa, mu=args.mu)
    verb = {"LONG": "BUY the spread", "SHORT": "SELL the spread", "FLAT": "DO NOTHING"}[r["action"]]
    print(f"  spread now          {args.x:+.6g}   (centre {args.mu:+.6g}, so {r['deviation']:+.6g} away"
          f" = {r['z']:+.2f} stationary sd)")
    print(f"  optimal band  m*    +-{r['m_star']:.6g}   from s = {args.s:g} and cost = {args.cost:g}")
    print(f"  a full cycle earns  {r['cycle_profit']:+.6g}   (2 m* - cost)")
    if args.kappa:
        print(f"  at half-life {r['half_life']:.1f} it takes {r['expected_cycle_time']:.1f} periods,"
              f" so {r['rate']:+.6g} per period")
    edge = r["excess"]
    where = f"{edge:+.6g} past the band" if edge >= 0 else f"{-edge:.6g} short of it"
    print(f"\n  BERTRAM SAYS: {verb}   ({where})")
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    from .validate import run_all
    y = np.loadtxt(args.path, delimiter=",", skiprows=1, usecols=args.column)
    print(f"{len(y)} observations from {args.path}\n")
    ok = True
    for c in run_all(y):
        mark = "PASS" if c.passed else "FAIL"
        print(f"  [{mark}] {c.name}: {c.detail}")
        ok &= c.passed
    return 0 if ok else 1


def _cmd_proposal(args: argparse.Namespace) -> int:
    import pandas as pd
    from .backtest.proposal import PERIODS, POLICIES, Config, Fits, filter_policy, run, summarise
    if args.period == "test" and not args.unlock_test:
        print("2021-2025 is the locked holdout. Freeze the protocol on validation first; then pass --unlock-test, once.")
        return 2
    start, end = PERIODS[args.period]
    out = RESULTS_DIR / f"{datetime.now():%Y%m%d_%H%M%S}_proposal_{args.period}"
    out.mkdir(parents=True)
    pols = {k: POLICIES[k] for k in args.policies}
    pols |= {f"filter_p{p0}_u{u0}": filter_policy(p0, u0) for p0 in args.p0 for u0 in args.u0}
    summ, trades, daily = [], [], {}
    for kind in args.spreads:
        base = dict(likelihood=args.likelihood, vol_stop=not args.no_vol_stop, hold=args.hold)
        fits = Fits(kind, Config(**base), seed=args.seed)
        fits.precompute(start, end)
        for cost in args.costs:
            cfg = Config(cost=cost, **base)
            for name, pol in pols.items():
                pnl, tr = run(fits, pol, cfg, start, end, record_gate=(name == "mle"))
                fits.save()
                summ.append({"spread": kind, "policy": name, "cost": cost, **summarise(pnl, tr)})
                trades.append(tr.assign(spread=kind, policy=name, cost=cost)); daily[(kind, name, cost)] = pnl
                print(f"  {kind} {name:22s} c={cost:.2f}  trades {len(tr):4d}  net {summ[-1]['net_pnl']:+8.2f}  sharpe {summ[-1]['sharpe']:+.2f}", flush=True)
    pd.DataFrame(summ).to_csv(out / "summary.csv", index=False)
    pd.concat(trades).to_csv(out / "trades.csv", index=False)
    pd.DataFrame(daily).to_csv(out / "daily_pnl.csv")
    (out / "config.json").write_text(json.dumps({"argv": sys.argv, **vars(args) | {"func": None}}, default=str, indent=2))
    print(f"\nwrote {out}")
    return 0


def _cmd_calibrate(args: argparse.Namespace) -> int:
    import pandas as pd
    from .simulate.calibration import run
    out = RESULTS_DIR / f"{datetime.now():%Y%m%d_%H%M%S}_calibration"
    out.mkdir(parents=True)
    df = pd.DataFrame(run(scales=tuple(args.scales), paths=args.paths, seed=args.seed))
    df.to_csv(out / "rows.csv", index=False)
    key = ["design", "scale", "hl", "window"]
    cov = df.filter(regex="_cov$").columns
    agg = df.groupby(key).agg(paths=("seed", "size"), nonconverged=("converged", lambda s: 1 - s.mean()),
                              base_enter=("base_enter", "mean"), filter_enter=("filter_enter", "mean"),
                              **{c: (c, "mean") for c in cov},
                              **{f"{e}_mstar_abs_err": (f"{e}_mstar_err", lambda s: s.abs().median()) for e in ("joint", "fixed", "mle")})
    agg.to_csv(out / "summary.csv")
    (out / "config.json").write_text(json.dumps({"argv": sys.argv, **vars(args) | {"func": None}}, default=str, indent=2))
    pd.set_option("display.width", 250)
    print(agg[["paths", "nonconverged", "base_enter", "filter_enter"] + [c for c in agg.columns if c.endswith(("kappa_cov", "m*_cov", "upper_cov"))]].round(3).to_string())
    print(f"\nwrote {out}")
    return 0


def _write_csv(path: Path, rows: list[dict]) -> None:
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _print_table(agg: list[dict]) -> None:
    cols = [("scenario", 18), ("model", 10), ("rule", 18),
            ("sharpe", 10), ("max_dd", 10), ("n_trades", 10), ("m*_err_%", 10)]
    header = f"  {'scenario':<18}{'model':>10}{'rule':>18}"
    header += "".join(f"{c:>{w}}" for c, w in cols[3:])
    print("\n" + header)
    print("  " + "-" * (len(header) - 2))
    for r in sorted(agg, key=lambda d: (d["scenario"], d["model"], d["rule"])):
        line = f"  {r['scenario']:<18}{r['model']:>10}{r['rule']:>18}"
        for key, w in zip(["sharpe", "max_drawdown", "n_trades", "m_star_pct_err"],
                          [w for _, w in cols[3:]]):
            v = r.get(key, float("nan"))
            line += f"{v:>{w}.2f}" if isinstance(v, (float, int)) else f"{v:>{w}}"
        print(line)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="ouspread", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("simulate", help="run the synthetic study")
    s.add_argument("--scenarios", nargs="+",
                   default=["constant", "kappa_break", "vol_jump", "random_walk"])
    s.add_argument("--models", nargs="+", default=["mle", "mle_bc", "grid"])
    s.add_argument("--paths", type=int, default=20)
    s.add_argument("--steps", type=int, default=1500)
    s.add_argument("--window", type=int, default=252)
    s.add_argument("--refit-every", type=int, default=5)
    s.add_argument("--cost", type=float, default=0.003, help="round-trip cost")
    s.add_argument("--draws", type=int, default=500)
    s.add_argument("--quantile", type=float, default=0.75)
    s.add_argument("--nsr-cap", type=float, default=0.35)
    s.add_argument("--seed", type=int, default=20261006)
    s.add_argument("--label", default="study")
    s.set_defaults(func=_cmd_simulate)

    sub.add_parser("scenarios", help="list scenarios").set_defaults(func=_cmd_scenarios)
    sub.add_parser("models", help="list models").set_defaults(func=_cmd_models)

    c = sub.add_parser("check", help="run data validation on a CSV")
    c.add_argument("path")
    c.add_argument("--column", type=int, default=1)
    c.set_defaults(func=_cmd_check)

    q = sub.add_parser("proposal", help="the proposal's market test on fixed crack-spread pairs")
    q.add_argument("--period", choices=["dev", "val", "test"], default="dev")
    q.add_argument("--spreads", nargs="+", default=["G", "D"])
    q.add_argument("--policies", nargs="+", default=["z2", "mle", "plugin"])
    q.add_argument("--p0", nargs="+", type=float, default=[0.80, 0.90, 0.95])
    q.add_argument("--u0", nargs="+", type=float, default=[0.25, 0.50, 1.00])
    q.add_argument("--costs", nargs="+", type=float, default=[0.02, 0.05, 0.10, 0.20])
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--likelihood", choices=["exact", "conditional"], default="exact", help="conditional = submitted text")
    q.add_argument("--no-vol-stop", action="store_true", help="the submitted fixed 4 s0 stop")
    q.add_argument("--hold", type=int, default=20)
    q.add_argument("--unlock-test", action="store_true", help="only for the single, final holdout run")
    q.set_defaults(func=_cmd_proposal)

    k = sub.add_parser("calibrate", help="the proposal's simulation study of posterior calibration (H1)")
    k.add_argument("--paths", type=int, default=500)
    k.add_argument("--scales", nargs="+", type=float, default=[5.0, 2.0])
    k.add_argument("--seed", type=int, default=20261015)
    k.set_defaults(func=_cmd_calibrate)

    g = sub.add_parser("signal", help="what Bertram's rule says about one spread level right now")
    g.add_argument("--x", type=float, required=True, help="the spread now")
    g.add_argument("--s", type=float, required=True, help="stationary sd of the spread")
    g.add_argument("--cost", type=float, required=True, help="round-trip cost, same units as x")
    g.add_argument("--mu", type=float, default=0.0, help="current centre (default 0)")
    g.add_argument("--kappa", type=float, default=None,
                   help="reversion speed; optional, m* does not depend on it")
    g.set_defaults(func=_cmd_signal)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
