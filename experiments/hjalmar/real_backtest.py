"""Walk-forward backtest of the proposal's rules on real crack spreads, development years 2010-2017 only.

run_held is backtest.engine.run_backtest with one change: the position lives in the HELD contract (nearest delivery
month with >= 30 business days left), P&L is the change WITHIN that contract, and moving to the next contract costs a
round trip. Signals use the held contract's own 252-day window, centred on its mean (the proposal's construction).
_selfcheck() asserts it reproduces run_backtest exactly when the held contract never changes.

Rules (all share one estimator and one refit schedule, so differences are the rule's):
  z=2            Gatev: enter at 2 s, exit at the centre (s from the plug-in MLE)
  bertram mle    band switching at m*(s_mle)
  bertram post   band switching at m*(posterior-mean s), noise-aware grid posterior (kgrid)
  post q=0.9     enter only beyond the 90% quantile of p(m*|D)  (the proposal's p_t >= p0, p0 = 0.9)
  NSR gate       bertram post, opening a leg only when Std(m*)/Mean(m*) is in the best 90% of windows (the proposal's U_t <= u0)
  kappa gate     bertram post, holding a leg only while the posterior 20% quantile of kappa is in the best 90% of windows
                 (closes open legs when it fails; the gate that did best in simulation)
Gate cut-offs are percentiles over these same 2010-2017 windows: in-sample, exploratory, in the gates' favour.
"""
import sys

import numpy as np
import pandas as pd
from spread_data import held, spread
from ouspread.backtest import BacktestConfig, run_backtest
from ouspread.backtest.metrics import max_drawdown, sharpe
from ouspread.models.base import Estimator
from ouspread.models.kalman.grid import KalmanGrid
from ouspread.models.mle.plugin import PluginMLE
from ouspread.rules import STATS, BertramRule
from ouspread.rules.gates import gate
from ouspread.rules.zscore import ZScoreRule

DEV = (pd.Timestamp("2010-01-01"), pd.Timestamp("2017-12-31"))
CFG = BacktestConfig(window=252, refit_every=5, lag=1, cost=0.05)


class Cached(Estimator):
    """Same posterior for the same window, so every rule sees identical fits (and the grid runs once)."""

    def __init__(self, est):
        super().__init__(); self.est, self.memo, self.name = est, {}, est.name

    def fit(self, y, rng):
        k = y.tobytes()
        if k not in self.memo: self.memo[k] = self.est.fit(y, np.random.default_rng(len(self.memo)))
        return self.memo[k]


def run_held(P, hall, est, rule, cfg, rng, first=None):
    A, col = P.values, {M: j for j, M in enumerate(P.columns)}
    rpos = pd.Series(np.arange(len(P)), P.index)
    rows = {j: np.flatnonzero(~np.isnan(A[:, j])) for j in {col[M] for M in hall.values}}
    T, Ms = hall.index, hall.values
    k0 = first if first is not None else next(k for k, (t, M) in enumerate(zip(T, Ms)) if t >= DEV[0] and np.searchsorted(rows[col[M]], rpos[t]) >= cfg.window)
    n = len(T); pos, pnl, costs = np.zeros(n), np.zeros(n), np.zeros(n)
    queue, cur, post, fitM, reason = {}, 0, None, None, []
    for k in range(k0, n):
        t, M = T[k], Ms[k]; j, r = col[M], rpos[T[k]]
        if k > k0:                                                   # P&L since yesterday's close, in yesterday's contract
            jp = col[Ms[k - 1]]; dl = A[r, jp] - A[rpos[T[k - 1]], jp]; pnl[k] = pos[k - 1] * (dl if np.isfinite(dl) else 0.0)
        tgt = queue.pop(k, cur)
        roll = k > k0 and M != Ms[k - 1]
        costs[k] = cfg.cost / 2 * (abs(cur) + abs(tgt)) if roll and cur else cfg.cost / 2 * abs(tgt - cur)
        pnl[k] -= costs[k]; cur = pos[k] = tgt
        L = A[rows[j], j]; i = int(np.searchsorted(rows[j], r))
        if i < cfg.window:                                           # contract too new (HO's 2013 ULSD switch): ineligible, go flat
            queue[k + cfg.lag] = 0; reason.append("ineligible"); continue
        w = L[i - cfg.window:i]; c = w.mean()
        if post is None or (k - k0) % cfg.refit_every == 0 or M != fitM: post, fitM = est.fit(w - c, rng), M
        pend = queue[max(queue)] if queue else cur
        d = rule.decide(L[i] - c, post, cfg.cost, pend); queue[k + cfg.lag] = d.target; reason.append(d.reason)
    s = slice(k0, n)
    return pd.DataFrame({"pnl": pnl[s], "pos": pos[s], "cost": costs[s]}, index=T[s]), reason


def _selfcheck():
    rng = np.random.default_rng(0); y = np.cumsum(rng.normal(0, 1, 900)) * 0.1 + np.sin(np.arange(900) / 15)
    idx = pd.bdate_range("2009-01-01", periods=900); P = pd.DataFrame({pd.Period("2030-01", "M"): y}, index=idx)
    hall = pd.Series([P.columns[0]] * 900, idx)
    for rule in (BertramRule(), ZScoreRule()):
        a = run_backtest(y, PluginMLE(), rule, CFG, np.random.default_rng(1))
        b, _ = run_held(P, hall, PluginMLE(), rule, CFG, np.random.default_rng(1), first=CFG.window)
        assert np.allclose(a.pnl, b.pnl.values) and np.array_equal(a.position, b.pos.values), rule.name


def summary(df, name, rule):
    legs = int((np.diff(df.pos.values, prepend=0) != 0).sum())
    gross = df.pnl + df.cost
    return dict(spread=name, rule=rule, sharpe_net=sharpe(df.pnl.values), sharpe_gross=sharpe(gross.values), pnl_net=df.pnl.sum(),
                pnl_gross=gross.sum(), cost=df.cost.sum(), per_year=df.pnl.sum() / (len(df) / 252), mdd=max_drawdown(df.pnl.values),
                position_changes=legs, in_market=float((df.pos != 0).mean()))


if __name__ == "__main__":
    _selfcheck(); print("self-check passed: run_held == run_backtest on a single contract")
    out = sys.argv[1] if len(sys.argv) > 1 else "."
    res = []
    for name in ("gasoline crack", "distillate crack"):
        P, B, V = spread(name); hall = held(B, V, 30); hall = hall[hall.index <= DEV[1]]
        mle, post = Cached(PluginMLE()), Cached(KalmanGrid(n_draws=400))
        base, _ = run_held(P, hall, post, BertramRule(name="bertram post"), CFG, np.random.default_rng(0))
        vals = {g: np.array([STATS[g](p, CFG.cost) for p in post.memo.values()]) for g in ("nsr", "kappa_q20")}
        thr = {g: np.quantile(v, 0.1) for g, v in vals.items()}                                # passes the best 90% of windows
        rules = [("z=2", mle, ZScoreRule(2.0, 0.0)), ("bertram mle", mle, BertramRule()), ("bertram post", post, BertramRule()),
                 ("post q=0.9", post, BertramRule(quantile=0.9)), ("NSR gate", post, BertramRule(gate=gate("nsr", thr["nsr"]), name="nsr")),
                 ("kappa gate", post, BertramRule(gate=gate("kappa_q20", thr["kappa_q20"]), name="kq", close=True))]
        for lab, est, rule in rules:
            df, _ = run_held(P, hall, est, rule, CFG, np.random.default_rng(0)); res.append(summary(df, name, lab))
            df.to_csv(f"{out}/{name.split()[0]}_{lab.replace(' ', '_').replace('=', '')}.csv")
        print(pd.DataFrame([r for r in res if r["spread"] == name]).round(3).to_string(index=False), flush=True)
    pd.DataFrame(res).to_csv(f"{out}/summary.csv", index=False)
