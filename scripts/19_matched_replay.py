"""Stage 19: the proposal's matched replay (section 5) -- is the gate's advantage real, or just trading less?

Replay the MLE-plug-in baseline's trades at identical pairs, dates, fills and exits, and apply the posterior gate (eq. 4) to accept
or skip each one. Then compare the accepted trades with:
  (a) random subsets of the baseline matched for COUNT;
  (b) random subsets matched for count AND entry-depth tercile (|S - mu| / m*, how far beyond the boundary the entry was).
(b) is the one that matters: a gate that only picks deep entries would look good for a reason that has nothing to do with
uncertainty. Development data 2003-2012, cost 5 bp round trip. Output: results/extension/tables/matched_replay.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/selective_pairs"))
import run_crsp

run_crsp.RAW = ROOT / "data/raw/equity"
from project import paths
from project.features import posterior_gate
from project.models import m_star, ou_mle
from project.online import GridOU
from project.simtrade import trade

WIN, REFIT, HOLD, STOP, NDRAW, C = 252, 5, 20, 4.0, 400, 5e-4
CELLS = [(0.80, 0.25), (0.90, 0.25), (0.95, 0.25), (0.90, 0.50)]
HL = np.geomspace(1, 2000, 50)


def one(key, s, beta, mu_dev, s_dev, seed):
    rng = np.random.default_rng(seed)
    T = len(s)
    mu = np.full(T, np.nan); h = np.full(T, np.nan); sc = np.full(T, np.nan)
    gates = {cell: (np.zeros(T, bool), np.zeros(T, bool)) for cell in CELLS}
    sig = np.geomspace(0.02, 8.0, 50) * s_dev
    lp = lambda k, sg: -0.5 * (np.log(sg / np.sqrt(2 * k) / s_dev) / 1.5) ** 2
    for a in range(WIN, T, REFIT):
        w = s[a - WIN + 1:a + 1]
        if not np.isfinite(w).all():
            continue
        g = GridOU(1, HL, sig, lp, m0=mu_dev, tau=5 * s_dev)
        for i in range(len(w) - 1):
            g.add(w[i:i + 1], w[i + 1:i + 2])
        kd, sd_, md = g.draws(NDRAW, rng)[0]
        _, s_mle, mu_mle = ou_mle(w)
        nxt = min(a + REFIT, T)
        mu[a:nxt], h[a:nxt], sc[a:nxt] = mu_mle, float(m_star(s_mle, C)), s_mle
        for cell in CELLS:
            p0, u0 = cell
            for t in range(a, nxt):
                gates[cell][0][t] = posterior_gate(s[t], md, sd_, C, +1, p0, u0)
                gates[cell][1][t] = posterior_gate(s[t], md, sd_, C, -1, p0, u0)
    ok = np.isfinite(mu) & np.isfinite(h)
    pnl, ent, ext, net = trade(s, np.nan_to_num(mu), np.nan_to_num(h, nan=1e9), np.nan_to_num(sc, nan=1.0),
                               ok, ok, C, WIN, cap=HOLD, stop_k=STOP, delay=1)
    rows = []
    for e, x, nt in zip(ent, ext, net):
        sig_day = e - 1                                   # the signal fired the session before the fill
        if sig_day < WIN or not ok[sig_day]:
            continue
        side = 1 if s[sig_day] < mu[sig_day] else -1
        depth = abs(s[sig_day] - mu[sig_day]) / h[sig_day]
        r = dict(key=key, net=nt / (1 + beta), depth=depth, side=side)
        for cell in CELLS:
            r[f"accept {cell[0]:.2f}/{cell[1]:.2f}"] = bool(gates[cell][0 if side > 0 else 1][sig_day])
        rows.append(r)
    return rows


def main():
    R, P, Q, mem, gics = run_crsp.load()
    M = pd.read_csv(ROOT / "experiments/wide_stock_screen/out/pairs.csv").sample(n=1500, random_state=1)
    dates = R.index
    starts = [np.searchsorted(dates, pd.Timestamp(f"{y}-{m:02d}-01")) for y in range(2003, 2013) for m in (1, 7)]
    jobs = []
    for _, row in M.iterrows():
        f = starts[row.period]
        end = min(f + 126, len(dates))
        a, b = int(row.Y), int(row.X)
        seg = R[[a, b]].iloc[f - WIN:end]
        if seg.iloc[:WIN].isna().any().any():
            continue
        li = np.log((1 + seg).cumprod())
        s = (li[a] - row.beta * li[b]).ffill().values
        jobs.append((row.key, s, row.beta, s[:WIN].mean(), s[:WIN].std(), 8000 + len(jobs)))
    print(f"{len(jobs)} pair-periods", flush=True)
    T = pd.DataFrame([r for rs in Parallel(n_jobs=8, verbose=1)(delayed(one)(*j) for j in jobs) for r in rs])
    T.to_csv(paths.EXT_T / "matched_replay_trades.csv", index=False)
    T["tercile"] = pd.qcut(T.depth, 3, labels=[0, 1, 2])
    rng = np.random.default_rng(0)
    rows = []
    for cell in CELLS:
        col = f"accept {cell[0]:.2f}/{cell[1]:.2f}"
        acc = T[T[col]]
        n = len(acc)
        if n < 30:
            continue
        # (a) count-matched random subsets of the whole baseline
        a_draws = [T.net.sample(n, random_state=i).mean() for i in range(2000)]
        # (b) count- AND depth-tercile-matched
        want = acc.tercile.value_counts()
        b_draws = []
        for i in range(2000):
            parts = [T[T.tercile == k].net.sample(int(v), replace=False, random_state=1000 * i + k) for k, v in want.items()]
            b_draws.append(pd.concat(parts).mean())
        a_draws, b_draws = np.array(a_draws), np.array(b_draws)
        rows.append(dict(cell=f"{cell[0]:.2f}/{cell[1]:.2f}", accepted=n, baseline=len(T),
                         accepted_bp=1e4 * acc.net.mean(), baseline_bp=1e4 * T.net.mean(),
                         count_matched_bp=1e4 * a_draws.mean(), p_count=(a_draws >= acc.net.mean()).mean(),
                         depth_matched_bp=1e4 * b_draws.mean(), p_depth=(b_draws >= acc.net.mean()).mean(),
                         mean_depth_accepted=acc.depth.mean(), mean_depth_baseline=T.depth.mean()))
    D = pd.DataFrame(rows)
    D.round(4).to_csv(paths.EXT_T / "matched_replay.csv", index=False)
    pd.set_option("display.width", 240)
    print("\nMatched replay at 5 bp: accepted trades against random baseline subsets (net bp per trade)\n")
    print(D.round(2).to_string(index=False))
    print("\np_count / p_depth are the share of random matched subsets that did AT LEAST as well as the gate's picks.")


if __name__ == "__main__":
    main()
