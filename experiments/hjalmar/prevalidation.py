"""Pre-validation tests of the gate band on development and pre-sample data (pre-registered, DECISIONS 2026-10-24).  2018-20 is NOT touched."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from ouspread.backtest.proposal import POLICIES, Config, Fits, filter_policy, run

cfg, rng = Config(), np.random.default_rng(0)
P0, U0 = (0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95), (0.3, 0.4, 0.5, 0.75, 1.0, np.inf)
DEV, PRE = ("2010-01-01", "2017-12-31"), ("2006-10-01", "2009-12-31")


def sharpe(p):
    return float(np.sqrt(252) * p.mean() / p.std(ddof=1)) if p.std(ddof=1) > 0 else np.nan


def zpol(t):
    def pol(f, M, at, S, cfg, mle):
        mu, s, k, sd = mle; d = S - mu; return abs(d) >= t * sd, -int(np.sign(d)), {}
    return pol


def boot(n, block, rng):
    out = np.empty(n, int); i = 0
    while i < n:
        s, L = rng.integers(n), rng.geometric(1 / block); take = (s + np.arange(min(L, n - i))) % n; out[i:i + len(take)] = take; i += len(take)
    return out


for kind, name in (("G", "gasoline"), ("D", "distillate")):
    f = Fits(kind, cfg); [f.precompute(*per) for per in (DEV, PRE)]
    cells, dev, pre, ntr = [(p, u) for p in P0 for u in U0], {}, {}, {}
    for p, u in cells:
        pol = POLICIES["mle"] if (p == 0 and np.isinf(u)) else filter_policy(p, u if np.isfinite(u) else 1e9)
        (dev[p, u], tr), (pre[p, u], _) = run(f, pol, cfg, *DEV), run(f, pol, cfg, *PRE); ntr[p, u] = len(tr)
    print(f"\n{'=' * 8} {name} {'=' * 8}")
    S = pd.DataFrame({u: {p: sharpe(dev[p, u]) for p in P0} for u in U0}); print("(b) dev Sharpe, rows p0, columns U cap:\n" + S.round(2).to_string())
    nb = [sharpe(dev[p, u]) for p in (0.7, 0.8, 0.9) for u in (0.3, 0.4, 0.5)]; band = (0.8, 0.4)
    print(f"    band cell dev Sharpe {sharpe(dev[band]):+.2f}; mean of its 3x3 neighbourhood {np.nanmean(nb):+.2f} (min {np.nanmin(nb):+.2f}, max {np.nanmax(nb):+.2f})")
    ok = [c for c in cells if dev[c].std() > 0]; obs = np.array([sharpe(dev[c]) for c in ok]); M = np.c_[[dev[c].values - dev[c].values.mean() for c in ok]].T
    mx = np.array([np.nanmax(np.sqrt(252) * M[ix].mean(0) / M[ix].std(0, ddof=1)) for ix in (boot(len(M), 20, rng) for _ in range(5000))])
    rank = int((obs > sharpe(dev[band])).sum()) + 1
    print(f"(a) reality check over {len(ok)} cells: best cell Sharpe {np.nanmax(obs):+.2f}, p = {np.mean(mx >= np.nanmax(obs)):.2f} (null 95th percentile of the max {np.quantile(mx, .95):+.2f}); band ranks {rank} of {len(ok)}")
    print("(c) naive z-threshold benchmark (same exits, costs): " + ", ".join(f"z>={t}: {sharpe(run(f, zpol(t), cfg, *DEV)[0]):+.2f} ({len(run(f, zpol(t), cfg, *DEV)[1])} trades)" for t in (0.5, 1, 1.5, 2, 2.5, 3))
          + f", plug-in Bertram: {sharpe(dev[0.0, np.inf]):+.2f}")
    d, q = np.array([sharpe(dev[c]) for c in ok]), np.array([sharpe(pre[c]) for c in ok]); m = np.isfinite(d) & np.isfinite(q)
    print(f"(d) pre-sample 2006-10..2009-12: band Sharpe {sharpe(pre[band]):+.2f}; Spearman(dev, pre) over {m.sum()} cells = {spearmanr(d[m], q[m])[0]:+.2f}; "
          f"share of cells with positive pre-sample Sharpe {np.mean(q[m] > 0):.0%}, positive dev {np.mean(d[m] > 0):.0%}")
    print(f"(e) band trades in dev {ntr[band]} -> expected ~{ntr[band] * 3 / 8:.0f} in 2018-20 (pre-sample {len(run(f, filter_policy(*band), cfg, *PRE)[1])})")
