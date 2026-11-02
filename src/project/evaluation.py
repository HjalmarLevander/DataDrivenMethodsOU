"""Submission evaluation: common execution, calibration, selection and paired inference.

All primary policies use the same fixed-pair candidate schedule and frozen MLE exits.
P&L is USD/barrel per bundle; summaries also convert to dollars at 1,000 barrels.
"""

from __future__ import annotations
from dataclasses import asdict, dataclass, replace
from pathlib import Path
import argparse
import pickle

import numpy as np
import pandas as pd

from . import data, models as M, paths
from .models import JointMH, JointMLE, decay_weights, m_star
from .features import POLICIES, filter_policy, gate_stats

calendar, eligible_table, pair_panel, prior_constants = (
    data.calendar,
    data.eligible_table,
    data.pair_panel,
    data.prior_constants,
)
PERIODS = {
    "dev": ("2010-01-01", "2017-12-31"),
    "val": ("2018-01-01", "2020-12-31"),
    "test": ("2021-01-01", "2025-12-31"),
}


@dataclass(frozen=True)
class Config:
    cost: float = 0.05  # round trip across both legs, USD/bbl
    lag: int = 1
    hold: int = 20
    buffer: int = 5
    stop: float = 4.0
    window: int = 252
    refit: int = 5
    n_draws: int = 1000
    likelihood: str = "conditional"  # submitted conditional likelihood; exact is a sensitivity
    decay: float | None = (
        None  # half-life (sessions) of exponential observation weights; None = equal weights
    )
    decay_mode: str = "all"  # "all": weights in every estimate; "vol": equal-weight fit, scale s rescaled by recent volatility
    exits: str = "frozen"  # "frozen": centre, target and stop fixed at entry (the proposal); "update": re-estimated every refit
    vol_stop: bool = False  # volatility-scaled stop is an explicit sensitivity only

    warmup: int = 2000
    iters: int = 20000
    n_chains: int = 4
    prior_sd: float = 1.5
    mu_scale: float = 5.0

    def __post_init__(self):
        if self.cost < 0 or self.lag not in (1, 2) or self.hold <= self.lag:
            raise ValueError("Nonnegative cost, lag 1/2, and hold > lag required")
        if self.window < 3 or self.refit < 1 or self.buffer < 0 or self.stop <= 0:
            raise ValueError("Invalid window/refit/buffer/stop")
        if self.likelihood not in ("conditional", "exact"):
            raise ValueError("Unknown likelihood")
        if self.exits not in ("frozen", "update"):
            raise ValueError("Unknown exit mode")

    @property
    def need_left(self) -> int:
        return self.lag + self.hold + self.buffer


class Fits:
    """MLE and MCMC fits on the policy-independent schedule, cached in memory and (MCMC) on disk."""

    def __init__(self, kind: str, cfg: Config, seed: int = 0, cache: Path | None = None):
        self.kind, self.cfg, self.seed = kind, cfg, seed
        self.panel = pair_panel(kind)
        self.series = {
            M: g.set_index("date")[["level", "gap", "left"]] for M, g in self.panel.groupby("M")
        }
        el = eligible_table(kind, cfg.need_left, cfg.window)
        session_positions = pd.Series(calendar().get_indexer(el.index), index=el.index)
        run_id = ((el != el.shift()) | (session_positions.diff() != 1)).cumsum()
        k = el.groupby(run_id).cumcount()
        self.anchor = (
            pd.Series(el.index.values, el.index).where(k % cfg.refit == 0).ffill()
        )  # date -> its fit date
        self.candidate = el
        self.mu_dev, self.s_dev = prior_constants(kind, cfg.need_left, cfg.window)
        self.wdecay = (
            cfg.decay if cfg.decay_mode == "all" else None
        )  # decay inside the estimators only in "all" mode
        self.identity = {
            "source": paths.source_identity(),
            "inputs": data.input_identity(),
            "kind": kind,
            "seed": seed,
            "configuration": asdict(cfg),
            "prior": [self.mu_dev, self.s_dev],
        }
        self.identity_sha256 = paths.fingerprint(self.identity)
        self.cache = cache or paths.INTERIM / f"mcmc_{self.identity_sha256}.pkl"
        stored = pickle.loads(self.cache.read_bytes()) if self.cache.exists() else None
        if stored is not None and stored.get("identity_sha256") != self.identity_sha256:
            raise ValueError("Cache identity mismatch; do not reuse stale posterior draws")
        self._mle, self._mcmc = {}, (stored["draws"] if stored is not None else {})
        self._dirty = False

    def window(self, M, at):
        s = self.series[M]
        s = s[s.index <= at].iloc[-self.cfg.window :]
        return s.level.values, s.gap.values

    def _fit(self, M, at):
        """Raw MLE (mu, s, kappa, window sd) on the scheduled window, cached."""
        if (M, at) not in self._mle:
            y, g = self.window(M, at)
            p = JointMLE(likelihood=self.cfg.likelihood, decay=self.wdecay).fit(y, None, g)
            self._mle[M, at] = (float(p.mu[0]), float(p.s[0]), float(p.kappa[0]), float(y.std()))
        return self._mle[M, at]

    def mle(self, M, at):
        mu, s, k, sd = self._fit(M, at)
        return mu, s * self.vol_scale(M, at), k, sd

    def vol_scale(self, M, at):
        """ "vol" mode: decay-weighted / equal-weight sd of the fitted one-step residuals (1.0 otherwise)."""
        if self.cfg.decay is None or self.cfg.decay_mode != "vol":
            return 1.0
        if ("vs", M, at) not in self._mle:
            (mu, _, k, _), (y, _) = self._fit(M, at), self.window(M, at)
            e = y[1:] - mu - np.exp(-k) * (y[:-1] - mu)
            w = decay_weights(len(y), self.cfg.decay)[1:]
            self._mle["vs", M, at] = float(np.sqrt((w @ e**2) / w.sum() / np.mean(e**2)))
        return self._mle["vs", M, at]

    def mcmc(self, M, at):
        if (M, at) not in self._mcmc:
            self._mcmc[M, at] = _fit_one(self, M, at)
            self._dirty = True
        p, r = self._mcmc[M, at], self.vol_scale(M, at)
        return p if r == 1.0 else {**p, "s": p["s"] * r}

    def vol_ratio(self, M, t, at, n=20):
        """Daily-move sd over the last n sessions to t, over the same in the fitted window: >1 when the contract has entered
        its louder front months (the futures maturity effect)."""
        s = self.series[M].level
        recent = s[s.index <= t].values[-(n + 1) :]
        denominator = np.std(np.diff(self.window(M, at)[0]))
        return float(np.std(np.diff(recent)) / denominator) if denominator > 0 else np.inf

    def precompute(self, start, end, n_jobs=-1):
        """Fit every scheduled (pair, anchor) in [start, end] in parallel, so the backtest only reads the cache."""
        from joblib import Parallel, delayed

        c = self.candidate[
            (self.candidate.index >= pd.Timestamp(start))
            & (self.candidate.index <= pd.Timestamp(end))
        ]
        todo = sorted({(M, self.anchor[t]) for t, M in c.items()} - set(self._mcmc))
        if todo:
            got = Parallel(n_jobs=n_jobs)(delayed(_fit_one)(self, M, at) for M, at in todo)
            self._mcmc.update(zip(todo, got))
            self._dirty = True
            self.save()

    def save(self):
        if self._dirty:
            self.cache.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.cache.with_suffix(".tmp")
            temporary.write_bytes(
                pickle.dumps(
                    {
                        "identity_sha256": self.identity_sha256,
                        "identity": self.identity,
                        "draws": self._mcmc,
                    }
                )
            )
            temporary.replace(self.cache)
            self._dirty = False


def _fit_one(fits, M, at):
    y, g = fits.window(M, at)
    e = JointMH(
        n_draws=fits.cfg.n_draws,
        mu_dev=fits.mu_dev,
        s_dev=fits.s_dev,
        cost=0.05,
        likelihood=fits.cfg.likelihood,
        decay=fits.wdecay,
        warmup=fits.cfg.warmup,
        iters=fits.cfg.iters,
        n_chains=fits.cfg.n_chains,
        prior_sd=fits.cfg.prior_sd,
        mu_scale=fits.cfg.mu_scale,
    )
    p = e.fit(y, np.random.default_rng([fits.seed, M.ordinal, at.toordinal()]), g)
    d = e.diagnostics()
    return dict(
        kappa=p.kappa,
        s=p.s,
        mu=p.mu,
        converged=d["converged"],
        rhat=d["worst_rhat"],
        ess=min(d["worst_ess_bulk"], d["worst_ess_tail"]),
    )


def gate_stats(post: dict, S: float, c: float) -> dict:
    """The proposal's eq. 4 at level S: p_sell, p_buy (posterior boundary agreement) and U (threshold noise-to-signal)."""
    m = m_star(post["s"], c)
    return {
        "p_sell": float(np.mean(S >= post["mu"] + m)),
        "p_buy": float(np.mean(S <= post["mu"] - m)),
        "U": float(np.std(m) / np.mean(m)),
        "converged": bool(post["converged"]),
    }


# Historical array engine; final experiments use run() below.
def backtest(x, fits, c, hold=20, stop=4.0, start=0):
    """Trade one spread series with one position at a time.

    fits: {anchor index: (centre, entry band, scale, exit target, gate or None)}; the fit with the
    latest anchor <= i is used at close i. A signal at close i fills at close i+1. Exits (target,
    stop, timeout) are frozen at entry and also fill next close; no new entry on an exit's fill day.
    Returns daily P&L, net P&L per trade, and the index of the last exit fill.
    """
    if not fits:
        return np.zeros(len(x)), np.array([]), -1
    anchors = np.array(sorted(fits))
    pnl, trades = np.zeros(len(x)), []
    i, pos, last = max(anchors[0], start), None, -1
    while i < len(x) - 1:
        if pos is None:
            if i > anchors[-1] + 4:
                break
            centre, band, scale, target, gate = fits[anchors[anchors <= i][-1]]
            dev = x[i] - centre
            side = -np.sign(dev)
            if band <= abs(dev) < stop * scale and (gate is None or gate(x[i], side)):
                pos = dict(q=side, centre=centre, target=target, scale=scale, fill=i + 1)
                pnl[i + 1] -= c / 2
        else:
            pnl[i + 1] += pos["q"] * (x[i + 1] - x[i])
            dev = x[i] - pos["centre"]
            if (
                pos["q"] * dev >= pos["target"]
                or -pos["q"] * dev >= stop * pos["scale"]
                or i - pos["fill"] >= hold - 1
            ):
                pnl[i + 1] -= c / 2
                trades.append(pos["q"] * (x[i + 1] - x[pos["fill"]]) - c)
                pos, last = None, i + 1
                i += 1  # skip the exit's fill day
        i += 1
    return pnl, np.array(trades), last


def stats(pnl, trades):
    """Annualised Sharpe and Sortino of daily P&L (flat days included), max drawdown, trade stats."""
    equity = np.r_[0.0, np.cumsum(pnl)]
    downside = np.sqrt(np.mean(np.minimum(pnl, 0) ** 2))
    return dict(
        total=pnl.sum(),
        sharpe=np.sqrt(252) * pnl.mean() / pnl.std(ddof=1),
        sortino=np.sqrt(252) * pnl.mean() / downside,
        max_dd=np.max(np.maximum.accumulate(equity) - equity),
        trades=len(trades),
        mean_net=trades.mean() if len(trades) else np.nan,
    )


# Bertram replication orchestration (unchanged numerical checks).
from . import plotting as P

cfg = paths.config()
R = cfg["replication"]
S, DT, N, SEED = R["s"], R["dt"], R["n_cycles"], cfg["seed"]
K20 = np.log(2) / 20  # half-life 20 sessions, used for single examples


def save_table(name, table):
    table.round(8).to_csv(paths.REPL_T / f"{name}.csv", index=False)
    print(f"\n{name}\n{table.round(4).to_string(index=False)}")


def simulate_cells():
    """Fine Euler cycles, cached only under exact source/configuration identities."""
    key = paths.fingerprint({"source": paths.source_identity(), "replication": R, "seed": SEED})
    cache = paths.INTERIM / f"replication_cycles_{key}.npz"
    keys = [(kappa, m) for kappa in R["kappas"] for m in R["m_grid"]]
    if cache.exists():
        with np.load(cache) as stored:
            return {key: stored[f"cell_{i}"].copy() for i, key in enumerate(keys)}
    sims = {}
    for kappa in R["kappas"]:
        for j, m in enumerate(R["m_grid"]):
            sims[kappa, m] = M.many_trades(
                kappa, S * np.sqrt(2 * kappa), -m * S, m * S, DT, N, SEED + j
            )
    np.savez_compressed(cache, **{f"cell_{i}": sims[key] for i, key in enumerate(keys)})
    return sims


def standard_deviation_mcse(x):
    """Delta-method MCSE from the fourth moment; passage times are not Gaussian."""
    x = np.asarray(x, float)
    variance = np.mean((x - x.mean()) ** 2)
    if variance <= 0:
        return 0.0
    fourth = np.mean((x - x.mean()) ** 4)
    return float(np.sqrt(max(0.0, fourth - variance**2) / len(x)) / (2 * np.sqrt(variance)))


def check_trade_length_mean(sims):
    """Bertram's E[T] (eq. 9) against the mean of the simulated trades."""
    rows = []
    for (kappa, m), T in sims.items():
        theory = M.expected_cycle_time(m * S, kappa, S)
        rows.append(
            dict(
                half_life=np.log(2) / kappa,
                m_over_s=m,
                theory=theory,
                simulated=T.mean(),
                se=T.std() / np.sqrt(N),
                rel_err=T.mean() / theory - 1,
            )
        )
    return pd.DataFrame(rows)


def check_simulation_step():
    """The simulated trades approach the formula as the Euler step dt shrinks (half-life 20, band 0.25 s)."""
    theory = M.expected_cycle_time(0.25 * S, K20, S)
    rows = []
    for dt in (0.01, 0.001, 0.0001):
        T = M.many_trades(K20, S * np.sqrt(2 * K20), -0.25 * S, 0.25 * S, dt, N, 3)
        rows.append(dict(dt=dt, rel_err=T.mean() / theory - 1, se=T.std() / np.sqrt(N) / theory))
    return pd.DataFrame(rows)


def check_optimal_band():
    """Claim: m* maximises (2m - c) / E[T]. Solve three independent ways: first-order condition, table, brute force."""
    grid = np.linspace(1e-4, 8 * S, 400_001)
    rows = []
    for c in [c for c in R["costs"] if c > 0]:
        brute = grid[np.argmax(np.where(2 * grid > c, M.rate(grid, 0.03, S, c), -np.inf))]
        rows.append(
            dict(
                c_over_s=c,
                foc_root=M.m_star_foc(S, c),
                table=float(M.m_star(S, c)),
                brute_force=brute,
            )
        )
    return pd.DataFrame(rows)


def check_trade_length_variance(sims):
    """Bertram's V[T] (eq. 10, with his Psi = psi - psi(1)) against the spread of the same simulated trades."""
    rows = []
    for (kappa, m), T in sims.items():
        rows.append(
            dict(
                half_life=np.log(2) / kappa,
                m_over_s=m,
                sd_formula=np.sqrt(M.bertram_variance(-m, m)) / kappa,
                sd_simulated=T.std(),
                se=standard_deviation_mcse(T),
            )
        )
    return pd.DataFrame(rows)


ALPHA, ETA = (
    180.9670,
    0.1538,
)  # Bertram's example (ANZ.AX / ANZ.NZ), used in his Tables 1-2 and Figures 1-5
PAPER_T1 = [
    (0.001, -0.0047152, -0.0048750, 0.49236, 0.492250),
    (0.002, -0.0060232, -0.0063549, 0.44219, 0.441760),
    (0.003, -0.0069778, -0.0074910, 0.40214, 0.401160),
    (0.004, -0.0077651, -0.0084682, 0.36797, 0.366200),
    (0.005, -0.0084523, -0.0093531, 0.33790, 0.335130),
    (0.006, -0.0090721, -0.0101780, 0.31095, 0.306960),
    (0.015, -0.0133720, -0.0165920, 0.14860, 0.127780),
    (0.0175, -0.0143940, -0.0182670, 0.11961, 0.094441),
    (0.020, -0.0153880, -0.0199340, 0.09536, 0.067177),
]
PAPER_T2 = [
    (0.001, -0.0046075, 9.2824, 0.49231, 0.0021698),
    (0.002, -0.0058600, 8.1947, 0.48757, 0.0023423),
    (0.003, -0.0068033, 7.3497, 0.47782, 0.0024544),
    (0.004, -0.0076014, 6.6449, 0.46638, 0.0025421),
    (0.005, -0.0083134, 6.0371, 0.45405, 0.0026159),
    (0.006, -0.0089681, 5.5027, 0.44115, 0.0026800),
    (0.015, -0.0138010, 2.5102, 0.31271, 0.0029518),
    (0.0175, -0.0150020, 2.0220, 0.27554, 0.0029215),
    (0.020, -0.0161780, 1.6249, 0.23890, 0.0028357),
]


def bertram_table1():
    """Bertram's Table 1: optimal entry a (eq. 13), its approximation (eq. 14) and the maximum expected return, per cost c."""
    rows = []
    for c, a_p, ap_p, mu_p, mup_p in PAPER_T1:
        a, ap = M.optimal_entry(c, ALPHA, ETA), M.optimal_entry_approx(c, ALPHA, ETA)
        rows.append(
            dict(
                c=c,
                a_paper=a_p,
                a_ours=a,
                a_approx_paper=ap_p,
                a_approx_ours=ap,
                mu_paper=mu_p,
                mu_ours=M.return_mean(a, -a, c, ALPHA, ETA),
                mu_approx_paper=mup_p,
                mu_approx_ours=M.return_mean(ap, -ap, c, ALPHA, ETA),
            )
        )
    return pd.DataFrame(rows)


def bertram_table2(c=0.001):
    """Bertram's Table 2: the Sharpe-maximising entry a (eq. 16), S*, mu and sigma^2, per risk-free rate rf."""
    rows = []
    for rf, a_p, S_p, mu_p, v_p in PAPER_T2:
        a = M.optimal_sharpe_entry(c, rf, ALPHA, ETA)
        rows.append(
            dict(
                rf=rf,
                a_paper=a_p,
                a_ours=a,
                S_paper=S_p,
                S_ours=M.sharpe(a, -a, c, rf, ALPHA, ETA),
                mu_paper=mu_p,
                mu_ours=M.return_mean(a, -a, c, ALPHA, ETA),
                var_paper=v_p,
                var_ours=M.return_var(a, -a, c, ALPHA, ETA),
            )
        )
    return pd.DataFrame(rows)


def check_returns(alpha=np.log(2) / 20, eta=np.sqrt(2 * np.log(2) / 20), c=0.1, n=10_000, dt=DT):
    """E[Return] and V[Return] per unit time against simulation. Simulated trades are strung together; over blocks of
    length L the return is r times the number of completed trades, so mean / L -> E[Return] and variance / L -> V[Return]."""
    rows = []
    for j, (a, m) in enumerate(((-0.5, 0.5), (-1.0, 1.0), (-1.0, 0.5), (-0.25, 1.0))):
        T = M.many_trades(alpha, eta, a, m, dt, n, SEED + 200 + j)
        L = 40 * T.mean()
        n_done = np.bincount((np.cumsum(T) // L).astype(int))[
            :-1
        ]  # completed trades per block (last block partial)
        R = (m - a - c) * n_done
        rows.append(
            dict(
                a=a,
                m=m,
                E_return_formula=M.return_mean(a, m, c, alpha, eta),
                E_return_simulated=R.mean() / L,
                V_return_formula=M.return_var(a, m, c, alpha, eta),
                V_return_simulated=R.var() / L,
                blocks=len(R),
            )
        )
    return pd.DataFrame(rows)


def run_replication():
    paths.ensure()
    print("Section 2: trade length and return, formula vs simulation")
    sims = simulate_cells()
    T1 = check_trade_length_mean(sims)
    save_table("T1_cycle_time", T1)
    T1b = check_simulation_step()
    save_table("T1b_cycle_time_convergence", T1b)
    save_table("T3_trade_length_variance", check_trade_length_variance(sims))
    save_table("T6_return_mean_variance", check_returns())
    save_table("T2_m_star_vs_cost", check_optimal_band())

    print("Section 3: optimal strategies, Bertram's Tables 1 and 2")
    save_table("T4_bertram_table1", bertram_table1())
    save_table("T5_bertram_table2", bertram_table2())

    print("Figures")
    P.replication_figures(T1, T1b, sims, np.random.default_rng(SEED))
    paths.write_json(
        paths.REPL_T / "manifest.json",
        {
            "source_sha256": paths.source_identity(),
            "seed": SEED,
            "replication_configuration": R,
            "status": "complete",
            "table_files": {p.name: paths.file_hash(p) for p in sorted(paths.REPL_T.glob("*.csv"))},
            "figure_files": {
                p.name: paths.file_hash(p) for p in sorted(paths.REPL_F.glob("*.png"))
            },
            "variance_mcse": "fourth-moment delta method; no Gaussian duration assumption",
        },
    )
    print(f"done: tables in {paths.REPL_T}, figures in {paths.REPL_F}")


def run(fits, policy, cfg, start="2010-01-01", end="2017-12-31", record_gate=False):
    """Event-driven fixed-pair execution, with explicit terminal positions and accounting.

    Orders fill after cfg.lag common-calendar sessions, at the first observed pair
    settlement on/after that date. Missing fills never use invented prices. Any
    resulting holding/delivery breach is recorded. Terminal exposure is marked,
    carried and disclosed, rather than silently dropped or closed with foresight.
    """
    cal = getattr(fits, "calendar", None)
    if cal is None:
        cal = calendar()
    days = cal[(cal >= pd.Timestamp(start)) & (cal <= pd.Timestamp(end))]
    pnl = pd.Series(0.0, index=days, name="pnl_usd_per_bbl")
    pos, order, last, trades = None, None, {}, []
    level = lambda month, t: fits.series[month].level.get(t, np.nan)
    for i, t in enumerate(days):
        exited = False
        if pos is not None:
            x = level(pos["M"], t)
            if np.isfinite(x):
                pnl[t] += pos["q"] * (x - last[pos["M"]])
                last[pos["M"]] = x
        if order is not None and i >= order["due_i"]:
            x = level(order["M"], t)
            if np.isfinite(x):
                pnl[t] -= cfg.cost / 2
                if order["side"] == "enter":
                    pos = {**order, "fill": t, "fill_i": i, "entry": x}
                    last[order["M"]] = x
                else:
                    left = int(fits.series[pos["M"]].left[t])
                    held = i - pos["fill_i"]
                    trades.append(
                        {
                            **pos,
                            "exit_reason": order["reason"],
                            "exit_signal": order["signal"],
                            "exit_fill": t,
                            "exit": x,
                            "held": held,
                            "gross": pos["q"] * (x - pos["entry"]),
                            "holding_limit_breach": held > cfg.hold,
                            "delivery_buffer_breach": left < cfg.buffer,
                        }
                    )
                    pos, exited = None, True
                order = None
        if order is not None:
            continue
        if pos is not None:
            x = level(pos["M"], t)
            if not np.isfinite(x):
                continue
            if cfg.exits == "update" and i > pos["fill_i"] and (i - pos["fill_i"]) % cfg.refit == 0:
                mu_u, s_u, _, _ = fits.mle(pos["M"], t)
                vr = fits.vol_ratio(pos["M"], t, t)
                pos.update(
                    mu_e=mu_u,
                    m0_e=float(m_star(s_u, cfg.cost)),
                    s0_e=s_u,
                    stop_e=cfg.stop * s_u * (max(1.0, vr) if cfg.vol_stop else 1.0),
                )
            dev, left = x - pos["mu_e"], int(fits.series[pos["M"]].left[t])
            reason = (
                "profit"
                if pos["q"] * dev >= pos["m0_e"]
                else "stop"
                if -pos["q"] * dev >= pos["stop_e"]
                else "timeout"
                if i - pos["fill_i"] >= cfg.hold - cfg.lag
                else "delivery"
                if left - cfg.lag <= cfg.buffer
                else None
            )
            if reason:
                order = {
                    "side": "exit",
                    "M": pos["M"],
                    "reason": reason,
                    "signal": t,
                    "due_i": i + cfg.lag,
                }
            continue
        if exited or t not in fits.candidate.index or i + cfg.lag >= len(days):
            continue
        month, anchor = fits.candidate[t], fits.anchor[t]
        S = level(month, t)
        if not np.isfinite(S):
            continue
        mle = fits.mle(month, anchor)
        mu, s = mle[:2]
        if abs(S - mu) >= cfg.stop * s:
            continue
        fits.decision_date = t
        enter, q, info = policy(fits, month, anchor, S, cfg, mle)
        # A plug-in entry already through the common MLE profit boundary cannot
        # be a comparable trade. This explicit admissibility restriction is logged.
        if enter and q and q * (S - mu) >= float(m_star(s, cfg.cost)):
            enter = False
        if enter and q:
            if record_gate:
                g = gate_stats(fits.mcmc(month, anchor), S, cfg.cost)
                info |= {
                    "p": g["p_buy"] if q > 0 else g["p_sell"],
                    "U": g["U"],
                    "converged": g["converged"],
                }
            vr = fits.vol_ratio(month, t, anchor) if cfg.vol_stop else 1.0
            order = {
                "side": "enter",
                "M": month,
                "q": q,
                "signal": t,
                "anchor": anchor,
                "mu_e": mu,
                "m0_e": float(m_star(s, cfg.cost)),
                "s0_e": s,
                "stop_e": cfg.stop * s * (max(1.0, vr) if cfg.vol_stop else 1.0),
                "S_signal": S,
                "due_i": i + cfg.lag,
                **info,
            }
    columns = [
        "M",
        "q",
        "signal",
        "anchor",
        "fill",
        "fill_i",
        "entry",
        "mu_e",
        "m0_e",
        "s0_e",
        "stop_e",
        "exit_signal",
        "exit_fill",
        "exit",
        "held",
        "gross",
        "exit_reason",
        "holding_limit_breach",
        "delivery_buffer_breach",
    ]
    tr = pd.DataFrame(trades) if trades else pd.DataFrame(columns=columns)
    tr["net"] = tr.gross.astype(float) - cfg.cost
    open_net = (
        float(pos["q"] * (last[pos["M"]] - pos["entry"]) - cfg.cost / 2) if pos is not None else 0.0
    )
    terminal = (
        None
        if pos is None
        else {
            str(k): str(v) if isinstance(v, (pd.Timestamp, pd.Period)) else v
            for k, v in pos.items()
        }
    )
    pnl.attrs.update(
        terminal_position=terminal,
        terminal_mark=None if pos is None else last[pos["M"]],
        pending_order=None
        if order is None
        else {
            k: str(v) if isinstance(v, (pd.Timestamp, pd.Period)) else v for k, v in order.items()
        },
        completed_net=float(tr.net.sum()),
        open_net=open_net,
        reconciliation_error=float(pnl.sum() - tr.net.sum() - open_net),
    )
    if not np.isclose(pnl.attrs["reconciliation_error"], 0.0, atol=1e-8):
        raise ArithmeticError("Daily P&L does not reconcile with closed and marked open trades")
    return pnl, tr


def summarise(pnl, tr, cost=0.05, capital=100000, multiplier=1000):
    """Flat-day-inclusive metrics; dollar returns use fixed reporting capital, not margin."""
    x = np.asarray(pnl, float)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("A nonempty finite daily P&L series is required")
    dollars = x * multiplier
    returns = dollars / capital
    sd = x.std(ddof=1) if len(x) > 1 else np.nan
    eq = np.r_[0.0, dollars.cumsum()]
    n = len(tr)
    terminal = getattr(pnl, "attrs", {}).get("terminal_position")
    marked_open = getattr(pnl, "attrs", {}).get("open_net", 0.0)
    open_days = (len(x) - 1 - terminal["fill_i"]) if terminal is not None else 0
    filled_entries = n + int(terminal is not None)
    out = {
        "net_pnl": float(x.sum()),
        "net_pnl_usd": float(dollars.sum()),
        "annualized_mean_return": float(252 * returns.mean()),
        "annualized_volatility": float(np.sqrt(252) * returns.std(ddof=1)),
        "sharpe": float(np.sqrt(252) * x.mean() / sd) if sd > 0 else np.nan,
        "max_drawdown": float(np.max(np.maximum.accumulate(eq) - eq)),
        "n_trades": n,
        "n_open": int(terminal is not None),
        "terminal_open_net": marked_open,
        "round_trip_cost_per_bbl": cost,
        "total_cost_usd": float((n + filled_entries) * cost / 2 * multiplier),
        "leg_transactions": 2 * (n + filled_entries),
        "annualized_bundle_transactions": float(252 * (n + filled_entries) / len(x)),
        "time_in_market": float((tr.held.sum() + open_days) / len(x)),
        "capital_usd": capital,
        "barrels_per_bundle": multiplier,
        "accounting_error": getattr(pnl, "attrs", {}).get("reconciliation_error", np.nan),
        "holding_limit_breaches": int(tr.holding_limit_breach.sum()) if n else 0,
        "delivery_buffer_breaches": int(tr.delivery_buffer_breach.sum()) if n else 0,
    }
    out |= {
        "win_rate": float((tr.net > 0).mean()) if n else np.nan,
        "mean_net": float(tr.net.mean()) if n else np.nan,
        "fixed_ledger_break_even_round_trip_cost": float(tr.gross.mean()) if n else np.nan,
        "median_held": float(tr.held.median()) if n else np.nan,
    }
    out |= {
        f"exit_{reason}": float((tr.exit_reason == reason).mean()) if n else np.nan
        for reason in ("profit", "stop", "timeout", "delivery")
    }
    return out


def replay(trades, p0, u0, n_rand=5000, bins=3, seed=0):
    """Diagnostic only: fixed baseline trades, matched for count and entry-depth bins."""
    required = {"p", "U", "converged", "S_signal", "mu_e", "s0_e", "net"}
    if trades.empty:
        return {"baseline_trades": 0, "accepted": 0, "status": "no baseline trades"}
    if not required.issubset(trades):
        raise ValueError("Replay requires a baseline ledger recorded with record_gate=True")
    t = trades.dropna(subset=["p", "U"]).copy()
    accepted = t.converged.astype(bool) & (t.U <= u0) & (t.p >= p0)
    out = {
        "baseline_trades": len(t),
        "accepted": int(accepted.sum()),
        "baseline_mean_net": float(t.net.mean()),
    }
    if not accepted.any():
        return out | {"status": "no accepted trades"}
    depth = (t.S_signal - t.mu_e).abs() / t.s0_e
    t["bin"] = pd.qcut(depth.rank(method="first"), min(bins, len(t)), labels=False)
    want = t.loc[accepted, "bin"].value_counts()
    groups = {b: t.loc[t.bin == b, "net"].values for b in want.index}
    rng = np.random.default_rng(seed)
    sims = np.array(
        [
            np.mean(
                np.concatenate([rng.choice(groups[b], k, replace=False) for b, k in want.items()])
            )
            for _ in range(n_rand)
        ]
    )
    value = float(t.loc[accepted, "net"].mean())
    return out | {
        "status": "diagnostic counterfactual",
        "accepted_mean_net": value,
        "matched_mean_net": float(sims.mean()),
        "matched_mean_ci_low": float(np.quantile(sims, 0.025)),
        "matched_mean_ci_high": float(np.quantile(sims, 0.975)),
        "percentile_rank": float((sims < value).mean()),
        "n_random_subsets": n_rand,
    }


def annualized_sharpe(x, axis=0):
    x = np.asarray(x, float)
    sd = x.std(axis=axis, ddof=1)
    return np.divide(
        np.sqrt(252) * x.mean(axis=axis),
        sd,
        out=np.full_like(sd, np.nan, dtype=float),
        where=sd > 0,
    )


def synchronized_bootstrap(candidate, baseline, block=20, n_boot=5000, seed=0):
    """Non-circular moving blocks shared across strategies AND spread columns.

    Inputs: date-indexed DataFrames, one column per spread, already including flat
    days. Aggregate P&L is the sum across spreads. No independent CL resampling.
    Differences are candidate minus baseline; Sharpe differences are annualized.
    """
    if not candidate.index.equals(baseline.index) or not candidate.columns.equals(baseline.columns):
        raise ValueError("Bootstrap inputs must have identical dates and spread columns")
    if not candidate.index.is_monotonic_increasing or candidate.index.has_duplicates:
        raise ValueError("Unique chronological dates required")
    a, b = candidate.to_numpy(float), baseline.to_numpy(float)
    n = len(a)
    if a.ndim != 2 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Finite 2-D aligned daily P&L required")
    if block < 1 or block > n or n_boot < 2:
        raise ValueError("Require 1 <= block <= observations and at least two bootstrap draws")
    a = np.column_stack([a, a.sum(axis=1)])
    b = np.column_stack([b, b.sum(axis=1)])
    observed_pnl = (a - b).sum(axis=0)
    observed_sr = annualized_sharpe(a) - annualized_sharpe(b)
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    pnl_samples, sr_samples = np.empty((n_boot, a.shape[1])), np.empty((n_boot, a.shape[1]))
    for i in range(n_boot):
        starts = rng.integers(0, n - block + 1, nb)
        idx = (starts[:, None] + np.arange(block)).ravel()[:n]
        aa, bb = a[idx], b[idx]
        pnl_samples[i] = (aa - bb).sum(axis=0)
        sr_samples[i] = annualized_sharpe(aa) - annualized_sharpe(bb)
    rows = []
    for j, name in enumerate(list(candidate.columns) + ["combined"]):
        valid = np.isfinite(sr_samples[:, j])
        sr_ci = (
            np.quantile(sr_samples[valid, j], [0.025, 0.975]) if valid.any() else [np.nan, np.nan]
        )
        ci = np.quantile(pnl_samples[:, j], [0.025, 0.975])
        rows.append(
            {
                "spread": name,
                "block": block,
                "n_boot": n_boot,
                "observations": n,
                "pnl_difference": observed_pnl[j],
                "pnl_ci_low": ci[0],
                "pnl_ci_high": ci[1],
                "annualized_sharpe_difference": observed_sr[j],
                "sharpe_ci_low": sr_ci[0],
                "sharpe_ci_high": sr_ci[1],
                "valid_sharpe_bootstraps": int(valid.sum()),
                "synchronized_spreads": True,
                "bootstrap": "moving, non-circular",
            }
        )
    return pd.DataFrame(rows)


def select_gate(
    summary,
    daily,
    p_grid=(0.8, 0.9, 0.95),
    u_grid=(0.25, 0.5, 1),
    min_trades=30,
    fallback=(0.9, 0.5),
):
    """Choose combined validation Sharpe; ties break lexicographically by p0/u0."""
    rows = []
    for p0 in p_grid:
        for u0 in u_grid:
            name = gate_name(p0, u0)
            s = summary[summary.policy == name]
            if s.empty or name not in daily:
                raise ValueError(f"Missing validation evidence for {name}")
            total = daily[name].sum(axis=1)
            sr = float(annualized_sharpe(total))
            count = int(s.n_trades.sum())
            rows.append(
                {
                    "p0": p0,
                    "u0": u0,
                    "policy": name,
                    "completed_trades": count,
                    "combined_net_sharpe": sr,
                    "eligible": count >= min_trades and np.isfinite(sr),
                }
            )
    table = pd.DataFrame(rows)
    qualified = table[table.eligible].sort_values(
        ["combined_net_sharpe", "p0", "u0"], ascending=[False, True, True], kind="stable"
    )
    if qualified.empty:
        selected = {
            "p0": fallback[0],
            "u0": fallback[1],
            "insufficient_validation_evidence": True,
            "reason": "No gate has the minimum completed trades and a finite combined Sharpe",
        }
    else:
        row = qualified.iloc[0]
        selected = {
            "p0": float(row.p0),
            "u0": float(row.u0),
            "insufficient_validation_evidence": False,
            "completed_trades": int(row.completed_trades),
            "combined_net_sharpe": float(row.combined_net_sharpe),
        }
    return selected, table


def gate_name(p0, u0):
    return f"filter_p{p0:g}_u{u0:g}"


def configuration(cfg):
    x = cfg["extension"]
    inference = x["inference"]
    return Config(
        cost=x["primary_cost"],
        window=x["window"],
        refit=x["refit"],
        hold=x["hold"],
        stop=x["stop"],
        lag=x["lag"],
        buffer=x["buffer"],
        likelihood=inference["likelihood"],
        n_draws=inference["n_draws"],
        warmup=inference["warmup"],
        iters=inference["iters"],
        n_chains=inference["n_chains"],
        prior_sd=inference["prior_sd"],
        mu_scale=inference["mu_scale"],
        vol_stop=False,
    )


def collect(fits_by_spread, policies, config, start, end, record_gate=True):
    rows, ledgers, daily, states = [], [], {name: {} for name in policies}, []
    for kind, fits in fits_by_spread.items():
        for name, policy in policies.items():
            pnl, tr = run(
                fits, policy, config, start, end, record_gate=record_gate and name == "mle"
            )
            rows.append(
                {
                    "spread": kind,
                    "policy": name,
                    "cost": config.cost,
                    **summarise(pnl, tr, cost=config.cost),
                }
            )
            daily[name][kind] = pnl
            ledgers.append(tr.assign(spread=kind, policy=name, cost=config.cost))
            states.append({"spread": kind, "policy": name, "cost": config.cost, **pnl.attrs})
        fits.save()
    return (
        pd.DataFrame(rows),
        pd.concat(ledgers, ignore_index=True),
        {k: pd.DataFrame(v) for k, v in daily.items()},
        states,
    )


def write_experiment(out, summary, ledger, daily, states, prefix=""):
    summary.to_csv(out / (prefix + "summary.csv"), index=False)
    ledger.to_csv(out / (prefix + "trades.csv"), index=False)
    pd.concat(daily, axis=1).to_csv(out / (prefix + "daily_pnl.csv"))
    paths.write_json(out / (prefix + "terminal_states.json"), states)


def require_market_data():
    missing = [str(p.relative_to(data.RAW)) for p in data.raw_files() if not p.exists()]
    if missing:
        raise FileNotFoundError("Licensed input files missing: " + ", ".join(missing))
    audit = data.specifications_audit()
    if not audit["verified"]:
        raise ValueError(
            "Market evaluation requires dated unit/multiplier verification: " + audit["reason"]
        )


def validate(cfg):
    from .features import participation_policy, volatility_policy

    require_market_data()
    primary = configuration(cfg)
    x = cfg["extension"]
    start, end = cfg["data"]["val"]
    fits = {kind: Fits(kind, primary, seed=cfg["seed"]) for kind in data.LEGS}
    for f in fits.values():
        f.precompute(start, end)
    policies = dict(POLICIES)
    for p in x["validation"]["p_grid"]:
        for u in x["validation"]["u_grid"]:
            policies[gate_name(p, u)] = filter_policy(p, u)
    out, manifest = paths.new_run("validation", cfg, data.input_identity())
    try:
        summary, ledger, daily, states = collect(fits, policies, primary, start, end)
        selected, grid = select_gate(
            summary,
            daily,
            x["validation"]["p_grid"],
            x["validation"]["u_grid"],
            x["validation"]["min_trades"],
            x["validation"]["fallback"],
        )
        write_experiment(out, summary, ledger, daily, states)
        grid.to_csv(out / "selection_grid.csv", index=False)
        target = int(
            summary.loc[
                summary.policy == gate_name(selected["p0"], selected["u0"]), "n_trades"
            ].sum()
        )
        controls, control_rows = {}, []
        for label, values, factory in [
            (
                "participation",
                x["controls"]["participation_grid"],
                lambda v: participation_policy(v, cfg["seed"]),
            ),
            ("volatility", x["controls"]["volatility_grid"], volatility_policy),
        ]:
            trials = {}
            for value in values:
                name = f"{label}_{value:g}"
                trial, *_ = collect(
                    fits, {name: factory(value)}, primary, start, end, record_gate=False
                )
                n = int(trial.n_trades.sum())
                trials[value] = abs(n - target)
                control_rows.append(
                    {
                        "control": label,
                        "value": value,
                        "trades": n,
                        "filter_trades": target,
                        "absolute_count_difference": abs(n - target),
                    }
                )
            controls[label] = min(trials, key=lambda v: (trials[v], v))
        pd.DataFrame(control_rows).to_csv(out / "control_selection.csv", index=False)
        protocol = {
            "schema": 1,
            "gate": selected,
            "controls": controls,
            "validation_run": manifest["run_id"],
            "validation_period": [start, end],
            "holdout_status": cfg["protocol"]["holdout_status"],
            "configuration_sha256": paths.fingerprint(cfg),
            "source_sha256": paths.source_identity(),
            "input_sha256": paths.fingerprint(data.input_identity()),
            "primary_execution": asdict(primary),
            "control_selection": "closest completed trade count; smaller value wins ties",
        }
        protocol["protocol_sha256"] = paths.fingerprint(protocol)
        paths.write_json(out / "frozen_protocol.json", protocol)
        frozen = paths.INTERIM / "frozen_protocol.json"
        if frozen.exists():
            raise FileExistsError(
                "A frozen protocol already exists; archive it explicitly before selecting again"
            )
        paths.write_json(frozen, protocol)
        paths.finish_run(out, manifest, selected_gate=selected, controls=controls)
        return out
    except Exception as exc:
        paths.finish_run(out, manifest, "failed", error=str(exc))
        raise


def load_protocol(cfg):
    protocol = __import__("json").loads((paths.INTERIM / "frozen_protocol.json").read_text())
    key = protocol.pop("protocol_sha256")
    if paths.fingerprint(protocol) != key:
        raise ValueError("Frozen protocol was changed")
    protocol["protocol_sha256"] = key
    for name, value in [
        ("configuration_sha256", paths.fingerprint(cfg)),
        ("source_sha256", paths.source_identity()),
        ("input_sha256", paths.fingerprint(data.input_identity())),
    ]:
        if protocol[name] != value:
            raise ValueError(
                f"Frozen protocol {name} differs from this run; do not silently reselect"
            )
    return protocol


def evaluate_market(cfg, period="dev"):
    from .features import participation_policy, volatility_policy

    require_market_data()
    if period == "test":
        if cfg["protocol"]["holdout_status"] != "confirmed_untouched":
            raise ValueError(
                "Holdout access is unresolved or previously examined; a confirmatory test is not authorized by this protocol"
            )
    protocol = load_protocol(cfg) if period != "dev" else None
    if protocol is not None:
        selected, controls = protocol["gate"], protocol["controls"]
    else:
        selected = {"p0": 0.9, "u0": 0.5}
        controls = {"participation": 1.0, "volatility": 1e6}
    primary = configuration(cfg)
    x = cfg["extension"]
    start, end = cfg["data"][period]
    fits = {kind: Fits(kind, primary, seed=cfg["seed"]) for kind in data.LEGS}
    for f in fits.values():
        f.precompute(start, end)
    policies = dict(POLICIES) | {
        "filter": filter_policy(selected["p0"], selected["u0"]),
        "participation_control": participation_policy(controls["participation"], cfg["seed"]),
        "volatility_control": volatility_policy(controls["volatility"]),
    }
    out, manifest = paths.new_run("market_" + period, cfg, data.input_identity())
    try:
        manifests = []
        for lag in x["execution_lags"]:
            for cost in x["costs"]:
                trial = replace(primary, cost=cost, lag=lag)
                # Eligibility must reflect the longer execution delay.
                trial_fits = (
                    fits
                    if lag == primary.lag
                    else {kind: Fits(kind, trial, seed=cfg["seed"]) for kind in data.LEGS}
                )
                prefix = f"lag{lag}_cost{cost:g}_"
                summary, ledger, daily, states = collect(trial_fits, policies, trial, start, end)
                write_experiment(out, summary, ledger, daily, states, prefix)
                intervals = []
                for name in policies:
                    if name == "filter":
                        continue
                    for block in x["bootstrap"]["blocks"]:
                        intervals.append(
                            synchronized_bootstrap(
                                daily["filter"],
                                daily[name],
                                block,
                                x["bootstrap"]["n_boot"],
                                cfg["seed"],
                            ).assign(comparison="filter_minus_" + name)
                        )
                pd.concat(intervals).to_csv(out / (prefix + "bootstrap.csv"), index=False)
                replay_rows = []
                for kind in data.LEGS:
                    base = ledger[(ledger.spread == kind) & (ledger.policy == "mle")]
                    replay_rows.append(
                        {
                            "spread": kind,
                            **replay(base, selected["p0"], selected["u0"], seed=cfg["seed"]),
                        }
                    )
                paths.write_json(out / (prefix + "matched_replay.json"), replay_rows)
                manifests.append({"lag": lag, "cost": cost, "prefix": prefix})
        diagnostics = []
        for kind, fitted in fits.items():
            for (month, anchor), posterior in fitted._mcmc.items():
                diagnostics.append(
                    {
                        "spread": kind,
                        "pair": str(month),
                        "anchor": str(anchor),
                        **{k: v for k, v in posterior.items() if not isinstance(v, np.ndarray)},
                    }
                )
        paths.write_json(out / "sampler_diagnostics.json", diagnostics)
        from .plotting import extension_figures

        extension_figures(out)
        paths.finish_run(
            out,
            manifest,
            period=period,
            gate=selected,
            controls=controls,
            protocol_sha256=None if protocol is None else protocol["protocol_sha256"],
            holdout_status=cfg["protocol"]["holdout_status"],
            comparisons=manifests,
            interpretation="development exploratory"
            if period == "dev"
            else "frozen protocol evaluation",
        )
        return out
    except Exception as exc:
        paths.finish_run(out, manifest, "failed", error=str(exc))
        raise


MU, COST, P0, U0 = 20.0, 0.05, 0.90, 0.50
_CALIBRATION_LOGH = np.linspace(0.0, np.log(2000.0), 160)


def calibration_simulate(
    design: str, hl: float, window: int, scale: float, rng
) -> tuple[np.ndarray, dict]:
    n = window + 1  # the last session is where entry is evaluated
    if design == "rw":
        phi = np.exp(-(lambda h: np.log(2) / h)(hl))
        sd = scale * np.sqrt(1 - phi**2)
        return MU + np.cumsum(rng.normal(0, sd, n)), {}
    k = np.full(n + 600, (lambda h: np.log(2) / h)(hl))
    if design == "drift":
        k[600:] = (lambda h: np.log(2) / h)(np.linspace(hl, 3 * hl, n))
    phi = np.exp(-k)
    x = np.empty(n + 600)
    x[0] = rng.normal(0, scale)
    e = rng.normal(0, scale * np.sqrt(1 - phi**2))
    jump = (
        (rng.random(n + 600) < 1 / 50) * rng.normal(0, 1.5 * scale, n + 600)
        if design == "jumps"
        else 0 * e
    )
    for t in range(1, n + 600):
        x[t] = phi[t] * x[t - 1] + e[t] + jump[t]
    s_true = (
        scale
        if design != "jumps"
        else np.sqrt(scale**2 + (1 / 50) * (1.5 * scale) ** 2 / (1 - phi[-1] ** 2))
    )
    return MU + x[600:], {"kappa": float(k[-1]), "s": float(s_true), "mu": MU}


def fixed_centre(y, s_dev):
    """(log h, log s) posterior with mu = window mean, same priors as the joint model; finite-grid quadrature on a 160 x 160 grid."""
    st = M.gap_stats(y)
    c = y.mean()
    ls = np.log(y.std()) + np.linspace(-1.5, 3.0, 160)
    H, S = np.meshgrid(_CALIBRATION_LOGH, ls, indexing="ij")
    lp = (
        M.ou_loglik(st, np.log(2) / np.exp(H), np.exp(S), c)
        - 0.5 * ((S - np.log(s_dev)) / 1.5) ** 2
    )
    w = np.exp(lp - lp.max()).ravel()
    w /= w.sum()
    return {
        "kappa": np.log(2) / np.exp(H).ravel(),
        "s": np.exp(S).ravel(),
        "mu": np.full(w.size, c),
        "w": w,
    }


def wq(x, w, p):
    o = np.argsort(x)
    cw = np.cumsum(w[o])
    return x[o][np.minimum(np.searchsorted(cw, p), len(x) - 1)]


def one_path(design, hl, window, scale, seed, inference=None, boundary_path=None):
    rng = np.random.default_rng(seed)
    y, truth = calibration_simulate(design, hl, window, scale, rng)
    fit, S = y[:-1], y[-1]  # fit on the window, decide at the next close
    mle = JointMLE().fit(fit, None)
    mu0, s0 = float(mle.mu[0]), float(mle.s[0])
    m0 = float(m_star(s0, COST))
    est = JointMH(mu_dev=MU, s_dev=scale, cost=COST, **(inference or {"n_draws": 2000}))
    p = est.fit(fit, np.random.default_rng(seed + 1))
    d = est.diagnostics()
    q = -np.sign(S - mu0)
    base = abs(S - mu0) >= m0 and abs(S - mu0) < 4 * s0
    m = m_star(p.s, COST)
    if boundary_path is not None:
        pd.DataFrame(
            {
                "kappa": p.kappa,
                "s": p.s,
                "mu": p.mu,
                "m_star": m,
                "lower": p.mu - m,
                "upper": p.mu + m,
            }
        ).to_csv(boundary_path, index=False)
    pdir = np.mean(S <= p.mu - m) if q > 0 else np.mean(S >= p.mu + m)
    row = dict(
        design=design,
        hl=hl,
        window=window,
        scale=scale,
        seed=seed,
        converged=d["converged"],
        rhat=d["worst_rhat"],
        ess=min(d["worst_ess_bulk"], d["worst_ess_tail"]),
        base_enter=bool(base),
        filter_enter=bool(base and d["converged"] and np.std(m) / np.mean(m) <= U0 and pdir >= P0),
    )
    row["p_direction"] = float(pdir)
    row["p_mcse_approx"] = float(np.sqrt(pdir * (1 - pdir) / max(1, row["ess"])))
    row["near_probability_cutoff"] = bool(abs(pdir - P0) <= 2 * row["p_mcse_approx"])
    row["threshold_relative_mcse_approx"] = float(
        np.std(m) / np.sqrt(max(1, row["ess"])) / np.mean(m)
    )
    if not truth:
        return row
    mt = float(m_star(truth["s"], COST))
    tv = {
        "kappa": truth["kappa"],
        "s": truth["s"],
        "mu": MU,
        "m*": mt,
        "lower": MU - mt,
        "upper": MU + mt,
    }
    fx = fixed_centre(fit, scale)
    fm = m_star(fx["s"], COST)
    draws = {
        "joint": (
            {"kappa": p.kappa, "s": p.s, "mu": p.mu, "m*": m, "lower": p.mu - m, "upper": p.mu + m},
            None,
        ),
        "fixed": (
            {
                "kappa": fx["kappa"],
                "s": fx["s"],
                "mu": fx["mu"],
                "m*": fm,
                "lower": fx["mu"] - fm,
                "upper": fx["mu"] + fm,
            },
            fx["w"],
        ),
    }
    for name, (dr, w) in draws.items():
        w = np.full(len(dr["s"]), 1 / len(dr["s"])) if w is None else w
        for k, v in dr.items():
            lo, med, hi = (wq(v, w, a) for a in (0.05, 0.5, 0.95))
            row[f"{name}_{k}_cov"] = bool(lo <= tv[k] <= hi)
            row[f"{name}_{k}_width"] = float(hi - lo)
            row[f"{name}_{k}_lo"] = float(lo)
            row[f"{name}_{k}_hi"] = float(hi)
            row[f"truth_{k}"] = float(tv[k])
        row[f"{name}_mstar_err"] = float(wq(dr["m*"], w, 0.5) / mt - 1)
    row["mle_mstar_err"] = m0 / mt - 1
    return row


def calibration_run(
    scales=(5.0, 2.0), hls=(5, 20, 60), windows=(126, 252, 504), paths=500, seed=20261015, n_jobs=-1
):
    from joblib import Parallel, delayed

    jobs = [("ou", hl, w, sc) for sc in scales for hl in hls for w in windows]
    jobs += [(d, 20, 252, scales[0]) for d in ("rw", "jumps", "drift")]
    return Parallel(n_jobs=n_jobs)(
        delayed(one_path)(d, hl, w, sc, seed + 1000 * j + i)
        for j, (d, hl, w, sc) in enumerate(jobs)
        for i in range(paths)
    )


def calibration_experiment(cfg, paths_per_design=None, smoke=False):
    from joblib import Parallel, delayed

    x = cfg["extension"]
    h = x["calibration"]
    count = paths_per_design if paths_per_design is not None else h["paths"]
    if count < 1:
        raise ValueError("Positive path count required")
    designs = [
        ("ou", hl, window, scale)
        for scale in h["scales"]
        for hl in h["half_lives"]
        for window in h["windows"]
    ]
    designs += [(d, 20, 252, h["scales"][0]) for d in ("rw", "jumps", "drift")]
    if smoke:
        designs, count = [("ou", 20, 252, 5.0)], 1
    out, manifest = paths.new_run("h1_smoke" if smoke else "h1_calibration", cfg)
    inference = x["inference"]
    jobs = [
        (d, hl, w, sc, cfg["seed"] + 1000 * j + i)
        for j, (d, hl, w, sc) in enumerate(designs)
        for i in range(count)
    ]
    try:
        generator = Parallel(n_jobs=1 if smoke else h["n_jobs"], return_as="generator")(
            delayed(one_path)(
                *job,
                inference=inference,
                boundary_path=out / "boundary_draws.csv" if i == 0 else None,
            )
            for i, job in enumerate(jobs)
        )
        rows = []
        # Persist each finished path immediately; interruptions retain auditable rows.
        with (out / "rows.jsonl").open("w") as stream:
            import json

            for row in generator:
                rows.append(row)
                stream.write(json.dumps(paths.json_value(row), allow_nan=False) + "\n")
                stream.flush()
        df = pd.DataFrame(rows)
        df.to_csv(out / "h1_rows.csv", index=False)
        metrics = {c: (c, "mean") for c in df.columns if c.endswith(("_cov", "_width"))}
        metrics |= {
            "paths": ("seed", "size"),
            "nonconverged": ("converged", lambda s: 1 - s.mean()),
            "base_enter": ("base_enter", "mean"),
            "filter_enter": ("filter_enter", "mean"),
            "near_probability_cutoff": ("near_probability_cutoff", "mean"),
        }
        for name in ("joint", "fixed", "mle"):
            metrics[name + "_mstar_abs_error"] = (name + "_mstar_err", lambda s: s.abs().median())
        agg = df.groupby(["design", "scale", "hl", "window"]).agg(**metrics).reset_index()
        for c in list(agg):
            if c.endswith("_cov"):
                agg[c + "_binomial_se"] = np.sqrt(agg[c] * (1 - agg[c]) / agg.paths)
        agg.to_csv(out / "h1_summary.csv", index=False)
        from .plotting import extension_figures

        extension_figures(out)
        full = not smoke and count >= 500 and len(designs) == 21
        paths.finish_run(
            out,
            manifest,
            evidence_scope="full design" if full else "small verification only",
            paths_per_design=count,
            designs=designs,
            complete_proposal_h1=full,
            coverage_includes_nonconverged=True,
            interpretation="Coverage under misspecification is a pseudo-parameter diagnostic, not valid OU calibration",
        )
        return out
    except Exception as exc:
        paths.finish_run(out, manifest, "failed", error=str(exc))
        raise


class SyntheticFits:
    """Raw synthetic levels through the same primary estimator and execution engine."""

    def __init__(self, cfg, seed=2010, n=384):
        self.cfg, self.seed, self.kind = cfg, seed, "synthetic"
        self.calendar = pd.bdate_range("2010-01-01", periods=n)
        rng = np.random.default_rng(seed)
        k, scale, centre = np.log(2) / 20, 5.0, 20.0
        phi = np.exp(-k)
        y = np.empty(n)
        y[0] = rng.normal(centre, scale)
        for i in range(1, n):
            y[i] = centre + phi * (y[i - 1] - centre) + rng.normal(0, scale * np.sqrt(1 - phi**2))
        month = pd.Period("2012-12", "M")
        self.series = {
            month: pd.DataFrame(
                {"level": y, "gap": 1, "left": np.arange(n + 100, 100, -1)}, index=self.calendar
            )
        }
        active = self.calendar[cfg.window :]
        self.candidate = pd.Series(month, index=active)
        self.anchor = pd.Series(
            [active[(i // cfg.refit) * cfg.refit] for i in range(len(active))], index=active
        )
        self.mu_dev, self.s_dev, self._mle, self._mcmc = centre, scale, {}, {}
        self.wdecay = None

    def window(self, month, at):
        frame = self.series[month].loc[:at].iloc[-self.cfg.window :]
        return frame.level.to_numpy(), frame.gap.to_numpy()

    def mle(self, month, at):
        if (month, at) not in self._mle:
            y, gaps = self.window(month, at)
            p = JointMLE(likelihood=self.cfg.likelihood).fit(y, None, gaps)
            self._mle[month, at] = float(p.mu[0]), float(p.s[0]), float(p.kappa[0]), float(y.std())
        return self._mle[month, at]

    def mcmc(self, month, at):
        if (month, at) not in self._mcmc:
            self._mcmc[month, at] = _fit_one(self, month, at)
        return self._mcmc[month, at]

    def vol_ratio(self, month, t, at, n=20):
        y = self.series[month].loc[:t].level.values[-(n + 1) :]
        denominator = np.std(np.diff(self.window(month, at)[0]))
        return float(np.std(np.diff(y)) / denominator) if denominator > 0 else np.inf

    def save(self):
        pass


def smoke_experiment(cfg):
    # The smoke window/refit are deliberately small in count, not weak in inference.
    primary = replace(configuration(cfg), refit=63)
    fits = SyntheticFits(primary, cfg["seed"])
    policies = dict(POLICIES) | {"filter": filter_policy(0.9, 0.5)}
    out, manifest = paths.new_run("execution_smoke", cfg)
    try:
        summary, ledger, daily, states = collect(
            {"synthetic": fits}, policies, primary, fits.calendar[0], fits.calendar[-1]
        )
        write_experiment(out, summary, ledger, daily, states)
        if fits._mcmc:
            p = next(iter(fits._mcmc.values()))
            m = m_star(p["s"], primary.cost)
            pd.DataFrame(
                {"mu": p["mu"], "m_star": m, "lower": p["mu"] - m, "upper": p["mu"] + m}
            ).to_csv(out / "boundary_draws.csv", index=False)
            paths.write_json(
                out / "sampler_diagnostics.json",
                [
                    {str(k): str(v) for k, v in {"pair": month, "anchor": at}.items()}
                    | {k: v for k, v in p.items() if not isinstance(v, np.ndarray)}
                    for (month, at), p in fits._mcmc.items()
                ],
            )
        from .plotting import extension_figures

        extension_figures(out)
        paths.finish_run(
            out,
            manifest,
            evidence_scope="synthetic execution verification only",
            execution_configuration=asdict(primary),
            holdout_status=cfg["protocol"]["holdout_status"],
        )
        return out
    except Exception as exc:
        paths.finish_run(out, manifest, "failed", error=str(exc))
        raise


def extension_main(argv=None):
    parser = argparse.ArgumentParser(description="Proposal-faithful research workflow")
    parser.add_argument(
        "--stage",
        choices=["smoke", "calibrate", "validate", "evaluate", "robustness"],
        default="smoke",
    )
    parser.add_argument("--period", choices=["dev", "val", "test"], default="dev")
    parser.add_argument(
        "--paths", type=int, help="H1 paths per design; below 500 is labelled verification only"
    )
    parser.add_argument("--config")
    args = parser.parse_args(argv)
    cfg = paths.config(args.config)
    paths.ensure()
    if args.stage == "smoke":
        out = smoke_experiment(cfg)
    elif args.stage == "calibrate":
        out = calibration_experiment(cfg, args.paths)
    elif args.stage == "validate":
        out = validate(cfg)
    elif args.stage == "robustness":
        out = robustness_experiment(cfg, args.period)
    else:
        out = evaluate_market(cfg, args.period)
    print(out)
    return 0


def evidence_report():
    """Regenerate the report's evidence index without manufacturing missing results."""
    import json

    rows = []
    current_source = paths.source_identity()
    for path in sorted(paths.EXT_T.glob("*/manifest.json")):
        manifest = json.loads(path.read_text())
        artifacts_ok = all(
            (path.parent / name).is_file() and paths.file_hash(path.parent / name) == digest
            for name, digest in manifest.get("outputs", {}).items()
        )
        figures_ok = all(
            (paths.ROOT / name).is_file() and paths.file_hash(paths.ROOT / name) == digest
            for name, digest in manifest.get("figures", {}).items()
        )
        rows.append(
            {
                "run": manifest["run_id"],
                "status": manifest["status"],
                "scope": manifest.get(
                    "evidence_scope", manifest.get("interpretation", "unspecified")
                ),
                "source_sha256": manifest["source_sha256"],
                "current_source": manifest["source_sha256"] == current_source,
                "artifacts_verified": artifacts_ok and figures_ok,
                "complete_proposal_h1": manifest.get("complete_proposal_h1", False),
            }
        )
    cfg = paths.config()
    missing = [str(p.relative_to(data.RAW)) for p in data.raw_files() if not p.exists()]
    text = [
        "# Evidence available for submission",
        "",
        "Generated from saved run manifests. Verification runs are not full calibration or market evidence.",
        "",
        f"Holdout access: **{cfg['protocol']['holdout_status']}**.",
        "Licensed raw inputs: **"
        + (
            "missing " + ", ".join(missing)
            if missing
            else "present; dated specifications still require audit"
        )
        + "**.",
        "",
        "| Run | Scope | Status | Current source | Artifact hashes verified |",
        "|---|---|---|---|---|",
    ]
    for row in rows:
        url = "../results/extension/tables/" + row["run"] + "/manifest.json"
        text.append(
            f"| [{row['run']}]({url}) | {row['scope']} | {row['status']} | {row['current_source']} | {row['artifacts_verified']} |"
        )
    text += [
        "",
        "## Claims that remain unavailable",
        "",
        "- A current, full 500-path-per-design H1 study unless explicitly identified above.",
        "- Empirical H2/H3 conclusions without the licensed inputs and complete market runs.",
        "- A confirmatory untouched-holdout claim while the access history is unresolved.",
        "",
        "Historical logs are retained as historical evidence; they are not silently relabelled as new-pipeline output.",
    ]
    (paths.ROOT / "report/evidence.md").write_text("\n".join(text) + "\n")
    paths.write_json(
        paths.EXT_T / "evidence_index.json",
        {
            "runs": rows,
            "missing_raw_inputs": missing,
            "holdout_status": cfg["protocol"]["holdout_status"],
        },
    )
    return rows


def robustness_experiment(cfg, period="dev"):
    """Predeclared model sensitivities; settings never selected on test outcomes."""
    require_market_data()
    if period == "test" and cfg["protocol"]["holdout_status"] != "confirmed_untouched":
        raise ValueError("Unresolved holdout access; no confirmatory sensitivity run")
    protocol = load_protocol(cfg) if period != "dev" else None
    gate = protocol["gate"] if protocol is not None else {"p0": 0.9, "u0": 0.5}
    base = configuration(cfg)
    start, end = cfg["data"][period]
    variants = [("primary", base)]
    variants += [(f"window_{w}", replace(base, window=w)) for w in (126, 504)]
    variants += [
        ("narrow_prior", replace(base, prior_sd=0.75, mu_scale=2.5)),
        ("wide_prior", replace(base, prior_sd=3.0, mu_scale=10.0)),
        ("stationary_initial_density", replace(base, likelihood="exact")),
    ]
    out, manifest = paths.new_run("robustness_" + period, cfg, data.input_identity())
    try:
        rows = []
        for name, setting in variants:
            fits = {kind: Fits(kind, setting, seed=cfg["seed"]) for kind in data.LEGS}
            policies = dict(POLICIES) | {"filter": filter_policy(gate["p0"], gate["u0"])}
            summary, ledger, daily, states = collect(fits, policies, setting, start, end)
            write_experiment(out, summary, ledger, daily, states, name + "_")
            rows.append(summary.assign(variant=name))
        pd.concat(rows).to_csv(out / "robustness_summary.csv", index=False)
        paths.finish_run(
            out,
            manifest,
            period=period,
            gate=gate,
            variants={name: asdict(setting) for name, setting in variants},
            interpretation="predeclared sensitivity; not a new parameter selection",
        )
        return out
    except Exception as exc:
        paths.finish_run(out, manifest, "failed", error=str(exc))
        raise
