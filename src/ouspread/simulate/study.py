"""The simulator: the project's main entry point.

Run every (scenario x model x rule) combination on synthetic data with known
truth, and report both parameter-recovery error and trading performance. This is
where a new model proves itself before anyone points it at a market.

Two kinds of score, and they are not the same thing:

* RECOVERY -- how close is the estimate to the truth? Only computable here.
  Reported as mean |log error| in s and kappa, and % error in the induced m*.
  The last one is what reaches the trading rule, so it is the one to watch.

* TRADING -- Sharpe, drawdown, trade count, gate rate from the walk-forward
  engine. A model can recover parameters well and still trade badly, or trade
  well on one scenario by luck; `n_paths` replications give the MC error needed
  to tell those apart.

Always report Monte Carlo standard errors. A Sharpe difference of 0.1 across 20
paths is noise.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..backtest.engine import BacktestConfig, run_backtest
from ..backtest.metrics import summarize
from ..core.bertram import m_star
from ..models.registry import create
from ..rules.base import Rule
from . import scenarios

__all__ = ["StudyConfig", "run_study", "recovery_error"]


@dataclass(frozen=True)
class StudyConfig:
    n_steps: int = 1500
    n_paths: int = 20
    seed: int = 20261006
    scenarios: tuple[str, ...] = ("constant", "kappa_break", "vol_jump",
                                  "vol_drift", "observation_noise", "random_walk")
    models: tuple[str, ...] = ("mle", "mle_bc", "grid")
    backtest: BacktestConfig = field(default_factory=BacktestConfig)


def recovery_error(post, path: scenarios.Path, t: int, c: float) -> dict:
    """Error of a posterior fitted at time `t` against the truth at time `t`.

    Returns nan for the random-walk null, where there is no true finite kappa to
    recover -- scoring against a nominal value there would invent an error.
    """
    if path.meta.get("is_null"):
        return {"log_s_err": np.nan, "log_kappa_err": np.nan, "m_star_pct_err": np.nan}

    k_hat = float(np.mean(post.kappa))
    s_hat = float(np.mean(post.s))
    k_true, s_true = float(path.kappa[t]), float(path.s[t])
    m_hat = float(m_star(s_hat, c))
    m_true = float(m_star(s_true, c))
    return {
        "log_s_err": abs(np.log(s_hat) - np.log(s_true)),
        "log_kappa_err": abs(np.log(k_hat) - np.log(k_true)),
        "m_star_pct_err": 100.0 * abs(m_hat - m_true) / m_true,
    }


def run_study(config: StudyConfig, rules: dict[str, Rule],
              verbose: bool = True) -> list[dict]:
    """Run the full grid. Returns one row per (scenario, model, rule, path).

    Rows are deliberately kept at the path level rather than pre-averaged, so
    the MC standard error can be computed afterwards and so an outlier path can
    be found rather than silently absorbed into a mean.
    """
    rows: list[dict] = []
    master = np.random.default_rng(config.seed)

    for scen_name in config.scenarios:
        scen = scenarios.get(scen_name)
        for path_i in range(config.n_paths):
            # One seed per (scenario, path), so every model sees the IDENTICAL
            # path. Paired comparisons are far more powerful than unpaired ones,
            # and this is free.
            path_seed = int(master.integers(0, 2 ** 31 - 1))
            path = scen(config.n_steps, np.random.default_rng(path_seed))

            for model_name in config.models:
                for rule_name, rule in rules.items():
                    rng = np.random.default_rng(path_seed + 1)
                    est = create(model_name, n_draws=config.backtest.n_draws)
                    try:
                        res = run_backtest(path.y, est, rule, config.backtest, rng)
                    except NotImplementedError:
                        if verbose:
                            print(f"  skip {model_name}: not implemented")
                        break

                    row = {"scenario": scen_name, "path": path_i,
                           "model": model_name, "rule": rule_name}
                    row.update(summarize(res))

                    # Recovery measured at the end of the path, where a filter
                    # has had the most time to adapt after any break.
                    t_end = config.n_steps - 1
                    w = path.y[t_end - config.backtest.window:t_end]
                    post = est.fit(w - w.mean(), rng)
                    row.update(recovery_error(post, path, t_end, config.backtest.cost))
                    rows.append(row)

            if verbose and (path_i + 1) % 5 == 0:
                print(f"  {scen_name}: {path_i + 1}/{config.n_paths} paths")

    return rows


def aggregate(rows: list[dict]) -> list[dict]:
    """Average over paths, with Monte Carlo standard errors."""
    keys = ("scenario", "model", "rule")
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)

    numeric = ["sharpe", "max_drawdown", "n_trades", "total_pnl", "gate_rate",
               "time_in_market", "log_s_err", "log_kappa_err", "m_star_pct_err"]
    out = []
    for g, rs in groups.items():
        row = dict(zip(keys, g))
        row["n_paths"] = len(rs)
        for col in numeric:
            vals = np.array([r.get(col, np.nan) for r in rs], float)
            vals = vals[~np.isnan(vals)]
            if vals.size:
                row[col] = float(vals.mean())
                row[f"{col}_se"] = float(vals.std(ddof=1) / np.sqrt(vals.size)) if vals.size > 1 else 0.0
        out.append(row)
    return out
