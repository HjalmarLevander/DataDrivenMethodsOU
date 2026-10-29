"""The proposal's execution (Section 3, Steps 3-4): an event-driven backtest on FIXED contract pairs.

One bundle per spread type. When flat, the candidate is the nearest eligible pair (data.pull.eligible_table, needing
lag + hold + buffer sessions of life, 252 prior settlements, volume in both legs the session before). Once a position is
open its pair is fixed until exit. A signal at close t fills at the next settlement of that pair.

Fits follow a schedule that does not depend on any policy: within each run of an unchanged candidate pair, refit at the
run's first session and every `refit` sessions after, on the pair's trailing `window` settlements up to and including that
session. So every policy and cost scenario sees exactly the same estimates, and they are cached (MCMC is the slow part).

Entry, decided by a policy (POLICIES), always excluded if already beyond the stop |S_t - mu_mle| >= stop * s_mle, or already
past the profit target q (S_t - mu_mle) >= m0 (only the plug-in can be; deviation 2, DECISIONS 2026-10-21).
At the signal e, freeze mu_e, m0_e = m*(theta_mle, c), s0_e from the MLE, for every policy (common exits).
Exit, checked at each close v with X = S_v - mu_e:  profit q X >= m0_e;  stop -q X >= stop * s0_e;  timeout, ordered so the
exit fills by `hold` sessions after entry;  delivery, ordered so it fills with at least `buffer` sessions to the deadline.
No new signal on the session an exit fills. Costs c/2 per bundle at each fill (c = round trip, both legs, USD/bbl).
P&L is in USD/bbl per bundle (x 1000 for dollars), marked to settlement daily inside the held pair.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..core.bertram import m_star
from ..data.pull import REPO_ROOT, calendar, eligible_table, pair_panel, prior_constants
from ..core.ou import decay_weights
from ..models.mcmc.metropolis import JointMH, JointMLE

__all__ = ["Config", "Fits", "POLICIES", "filter_policy", "run", "gate_stats", "summarise", "replay", "PERIODS"]


PERIODS = {"dev": ("2010-01-01", "2017-12-31"), "val": ("2018-01-01", "2020-12-31"), "test": ("2021-01-01", "2025-12-31")}


@dataclass(frozen=True)
class Config:
    cost: float = 0.05          # round trip across both legs, USD/bbl
    lag: int = 1
    hold: int = 20
    buffer: int = 5
    stop: float = 4.0
    window: int = 252
    refit: int = 5
    n_draws: int = 1000
    likelihood: str = "exact"   # deviation 1, for MCMC AND the MLE baseline: "conditional" is the submitted text
    decay: float | None = None  # half-life (sessions) of exponential observation weights; None = equal weights
    decay_mode: str = "all"     # "all": weights in every estimate; "vol": equal-weight fit, scale s rescaled by recent volatility
    exits: str = "frozen"       # "frozen": centre, target and stop fixed at entry (the proposal); "update": re-estimated every refit
    vol_stop: bool = True       # deviation 3: stop at stop * s0 * max(1, recent vol / window vol) (section 4)

    @property
    def need_left(self) -> int:
        return self.lag + self.hold + self.buffer


class Fits:
    """MLE and MCMC fits on the policy-independent schedule, cached in memory and (MCMC) on disk."""

    def __init__(self, kind: str, cfg: Config, seed: int = 0, cache: Path | None = None):
        self.kind, self.cfg, self.seed = kind, cfg, seed
        self.panel = pair_panel(kind)
        self.series = {M: g.set_index("date")[["level", "gap", "left"]] for M, g in self.panel.groupby("M")}
        el = eligible_table(kind, cfg.need_left)
        run_id = (el != el.shift()).cumsum()
        k = el.groupby(run_id).cumcount()
        self.anchor = pd.Series(el.index.values, el.index).where(k % cfg.refit == 0).ffill()   # date -> its fit date
        self.candidate = el
        self.mu_dev, self.s_dev = prior_constants(kind, cfg.need_left, cfg.window)
        self.wdecay = cfg.decay if cfg.decay_mode == "all" else None      # decay inside the estimators only in "all" mode
        tag = f"_{cfg.likelihood}_v2" + ("" if self.wdecay is None else f"_d{self.wdecay:g}")                    # v2: sheared, mixture-jump sampler with 20k draws per chain
        self.cache = cache or REPO_ROOT / "data" / "cache" / f"mcmc_{kind}_w{cfg.window}{tag}_s{seed}.pkl"
        self._mle, self._mcmc = {}, pickle.loads(self.cache.read_bytes()) if self.cache.exists() else {}
        self._dirty = False

    def window(self, M, at):
        s = self.series[M]; s = s[s.index <= at].iloc[-self.cfg.window:]
        return s.level.values, s.gap.values

    def _fit(self, M, at):
        """Raw MLE (mu, s, kappa, window sd) on the scheduled window, cached."""
        if (M, at) not in self._mle:
            y, g = self.window(M, at); p = JointMLE(likelihood=self.cfg.likelihood, decay=self.wdecay).fit(y, None, g)
            self._mle[M, at] = (float(p.mu[0]), float(p.s[0]), float(p.kappa[0]), float(y.std()))
        return self._mle[M, at]

    def mle(self, M, at):
        mu, s, k, sd = self._fit(M, at)
        return mu, s * self.vol_scale(M, at), k, sd

    def vol_scale(self, M, at):
        """"vol" mode: decay-weighted / equal-weight sd of the fitted one-step residuals (1.0 otherwise)."""
        if self.cfg.decay is None or self.cfg.decay_mode != "vol":
            return 1.0
        if ("vs", M, at) not in self._mle:
            (mu, _, k, _), (y, _) = self._fit(M, at), self.window(M, at)
            e = y[1:] - mu - np.exp(-k) * (y[:-1] - mu); w = decay_weights(len(y), self.cfg.decay)[1:]
            self._mle["vs", M, at] = float(np.sqrt((w @ e ** 2) / w.sum() / np.mean(e ** 2)))
        return self._mle["vs", M, at]

    def mcmc(self, M, at):
        if (M, at) not in self._mcmc:
            self._mcmc[M, at] = _fit_one(self, M, at); self._dirty = True
        p, r = self._mcmc[M, at], self.vol_scale(M, at)
        return p if r == 1.0 else {**p, "s": p["s"] * r}

    def vol_ratio(self, M, t, at, n=20):
        """Daily-move sd over the last n sessions to t, over the same in the fitted window: >1 when the contract has entered
        its louder front months (the futures maturity effect)."""
        s = self.series[M].level; recent = s[s.index <= t].values[-(n + 1):]
        return float(np.std(np.diff(recent)) / np.std(np.diff(self.window(M, at)[0])))

    def precompute(self, start, end, n_jobs=-1):
        """Fit every scheduled (pair, anchor) in [start, end] in parallel, so the backtest only reads the cache."""
        from joblib import Parallel, delayed
        c = self.candidate[(self.candidate.index >= pd.Timestamp(start)) & (self.candidate.index <= pd.Timestamp(end))]
        todo = sorted({(M, self.anchor[t]) for t, M in c.items()} - set(self._mcmc))
        if todo:
            got = Parallel(n_jobs=n_jobs)(delayed(_fit_one)(self, M, at) for M, at in todo)
            self._mcmc.update(zip(todo, got)); self._dirty = True; self.save()

    def save(self):
        if self._dirty:
            self.cache.parent.mkdir(parents=True, exist_ok=True); self.cache.write_bytes(pickle.dumps(self._mcmc)); self._dirty = False


def _fit_one(fits, M, at):
    y, g = fits.window(M, at)
    e = JointMH(n_draws=fits.cfg.n_draws, mu_dev=fits.mu_dev, s_dev=fits.s_dev, cost=0.05, likelihood=fits.cfg.likelihood, decay=fits.wdecay)
    p = e.fit(y, np.random.default_rng([fits.seed, M.ordinal, at.toordinal()]), g); d = e.diagnostics()
    return dict(kappa=p.kappa, s=p.s, mu=p.mu, converged=d["converged"], rhat=d["worst_rhat"], ess=min(d["worst_ess_bulk"], d["worst_ess_tail"]))


def gate_stats(post: dict, S: float, c: float) -> dict:
    """The proposal's eq. 4 at level S: p_sell, p_buy (posterior boundary agreement) and U (threshold noise-to-signal)."""
    m = m_star(post["s"], c)
    return {"p_sell": float(np.mean(S >= post["mu"] + m)), "p_buy": float(np.mean(S <= post["mu"] - m)),
            "U": float(np.std(m) / np.mean(m)), "converged": bool(post["converged"])}


# ---- entry policies: (fits, M, anchor, S, cfg, mle) -> (enter, q, info) -------------------------------------------
def _z2(f, M, at, S, cfg, mle):
    mu, s, k, sd = mle; d = S - mu
    return abs(d) >= 2 * sd, -int(np.sign(d)), {}


def _mle(f, M, at, S, cfg, mle):
    mu, s, k, sd = mle; d = S - mu
    return abs(d) >= float(m_star(s, cfg.cost)), -int(np.sign(d)), {}


def _plugin(f, M, at, S, cfg, mle):
    p = f.mcmc(M, at); mu, m = float(np.median(p["mu"])), float(np.median(m_star(p["s"], cfg.cost)))
    return p["converged"] and abs(S - mu) >= m, -int(np.sign(S - mu)), {}


def filter_policy(p0: float, u0: float):
    def pol(f, M, at, S, cfg, mle):
        enter, q, _ = _mle(f, M, at, S, cfg, mle)
        if not enter:
            return False, q, {}
        g = gate_stats(f.mcmc(M, at), S, cfg.cost); p = g["p_buy"] if q > 0 else g["p_sell"]
        return g["converged"] and g["U"] <= u0 and p >= p0, q, {"p": p, "U": g["U"], "converged": g["converged"]}
    return pol


POLICIES = {"z2": _z2, "mle": _mle, "plugin": _plugin}


def run(fits: Fits, policy, cfg: Config, start="2010-01-01", end="2017-12-31", record_gate=False):
    """Walk forward over sessions in [start, end]. Returns (daily P&L Series, trades DataFrame)."""
    cal = calendar(); days = cal[(cal >= pd.Timestamp(start)) & (cal <= pd.Timestamp(end))]
    lvl = lambda M, t: fits.series[M].level.get(t, np.nan)
    pnl, trades, pos, order, last = pd.Series(0.0, days), [], None, None, {}
    for i, t in enumerate(days):
        exited = False
        if pos is not None and np.isfinite(lvl(pos["M"], t)):                       # mark to market inside the held pair
            x = lvl(pos["M"], t); pnl[t] += pos["q"] * (x - last[pos["M"]]); last[pos["M"]] = x
        if order is not None and np.isfinite(lvl(order["M"], t)):                    # fills at this settlement
            x = lvl(order["M"], t); pnl[t] -= cfg.cost / 2
            if order["side"] == "enter":
                pos = {**order, "fill": t, "fill_i": i, "entry": x}; last[order["M"]] = x
            else:
                trades.append({**pos, "exit_reason": order["reason"], "exit_signal": order["signal"], "exit_fill": t, "exit": x,
                               "held": i - pos["fill_i"], "gross": pos["q"] * (x - pos["entry"])}); pos, exited = None, True
            order = None
        if order is not None:
            continue
        if pos is not None:                                                         # exits, decided at this close
            x = lvl(pos["M"], t)
            if not np.isfinite(x):
                continue
            if cfg.exits == "update" and i > pos["fill_i"] and (i - pos["fill_i"]) % cfg.refit == 0:   # learn while holding
                mu_u, s_u, _, _ = fits.mle(pos["M"], t); vr = fits.vol_ratio(pos["M"], t, t)
                pos.update(mu_e=mu_u, m0_e=float(m_star(s_u, cfg.cost)), s0_e=s_u, stop_e=cfg.stop * s_u * (max(1.0, vr) if cfg.vol_stop else 1.0))
            X, left = x - pos["mu_e"], int(fits.series[pos["M"]].left[t])
            reason = ("profit" if pos["q"] * X >= pos["m0_e"] else "stop" if -pos["q"] * X >= pos["stop_e"]
                      else "timeout" if i - pos["fill_i"] >= cfg.hold - cfg.lag else "delivery" if left - cfg.lag <= cfg.buffer else None)
            if reason:
                order = {"side": "exit", "M": pos["M"], "reason": reason, "signal": t}
            continue
        if exited or t not in fits.candidate.index:
            continue
        M, at = fits.candidate[t], fits.anchor[t]; S = lvl(M, t)
        mle = fits.mle(M, at); mu, s = mle[0], mle[1]
        if abs(S - mu) >= cfg.stop * s:                                             # already beyond the stop
            continue
        enter, q, info = policy(fits, M, at, S, cfg, mle)
        if enter and q != 0 and q * (S - mu) >= float(m_star(s, cfg.cost)):          # deviation 2: already past the profit target
            enter = False
        if enter and q != 0:
            if record_gate:
                g = gate_stats(fits.mcmc(M, at), S, cfg.cost); info |= {"p": g["p_buy"] if q > 0 else g["p_sell"], "U": g["U"], "converged": g["converged"]}
            vr = fits.vol_ratio(M, t, at)
            order = {"side": "enter", "M": M, "q": q, "signal": t, "anchor": at, "mu_e": mu, "m0_e": float(m_star(s, cfg.cost)),
                     "s0_e": s, "stop_e": cfg.stop * s * (max(1.0, vr) if cfg.vol_stop else 1.0), "vol_ratio": vr, "S_signal": S, **info}
    tr = pd.DataFrame(trades)
    if len(tr):
        tr["net"] = tr.gross - cfg.cost
    return pnl, tr


def summarise(pnl: pd.Series, tr: pd.DataFrame) -> dict:
    """Net P&L (USD/bbl per bundle), Sharpe of daily net P&L including flat days, and trade statistics."""
    sd = pnl.std(ddof=1); eq = pnl.cumsum()
    out = {"net_pnl": float(pnl.sum()), "sharpe": float(np.sqrt(252) * pnl.mean() / sd) if sd > 0 else np.nan,
           "max_drawdown": float((eq.cummax() - eq).max()), "n_trades": len(tr), "time_in_market": np.nan}
    if len(tr):
        out |= {"win_rate": float((tr.net > 0).mean()), "mean_net": float(tr.net.mean()), "median_held": float(tr.held.median()),
                **{f"exit_{k}": float((tr.exit_reason == k).mean()) for k in ("profit", "stop", "timeout", "delivery")},
                "time_in_market": float(tr.held.sum() / len(pnl))}
    return out


def replay(trades: pd.DataFrame, p0: float, u0: float, n_rand: int = 5000, bins: int = 3, seed: int = 0) -> dict:
    """Matched replay (Section 5): the baseline's own trades, accepted or skipped by the posterior gate.

    `trades` is one spread's MLE-policy ledger run with record_gate=True. Accepted = converged, U <= u0 and the trade's
    direction-specific p >= p0. The accepted trades' mean net P&L is compared with random baseline subsets of the same size
    drawn within entry-depth bins (|S_signal - mu_e| / s0_e terciles) in the same proportions: a diagnostic
    counterfactual, since skipping a trade would have freed the bundle for others.
    """
    t = trades.dropna(subset=["p", "U"]).copy()
    acc = t.converged.astype(bool) & (t.U <= u0) & (t.p >= p0)
    out = {"baseline_trades": len(t), "accepted": int(acc.sum()), "baseline_mean_net": float(t.net.mean())}
    if acc.sum() == 0:
        return out | {"accepted_mean_net": np.nan, "matched_mean_net": np.nan, "pct_rank": np.nan}
    depth = (t.S_signal - t.mu_e).abs() / t.s0_e
    t["bin"] = pd.qcut(depth.rank(method="first"), bins, labels=False)
    want = t[acc].bin.value_counts()
    rng = np.random.default_rng(seed); groups = {b: t[t.bin == b].net.values for b in want.index}
    sims = np.array([np.mean(np.concatenate([rng.choice(groups[b], k, replace=False) for b, k in want.items()])) for _ in range(n_rand)])
    a = float(t[acc].net.mean())
    return out | {"accepted_mean_net": a, "matched_mean_net": float(sims.mean()), "pct_rank": float((sims < a).mean())}
