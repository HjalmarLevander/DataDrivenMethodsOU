"""OU-likelihood baskets (Zhang-Leung-Aravkin 2018) on fixed futures contracts, MLE and MCMC versions (pre-registered, DECISIONS 2026-10-25).
Usage: python ou_basket.py"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import minimize

import futures_sweep as fs
from ouspread.data.pull import REPO_ROOT

GROUPS = {"energy": [("CL", 1.0, 0.01), ("RB", 42.0, 0.0042), ("HO", 42.0, 0.0042), ("BRN", 1.0, 0.01)],
          "grains": [("ZC", 1.0, 0.25), ("ZW", 1.0, 0.25), ("KE", 1.0, 0.25), ("ZS", 1.0, 0.25)]}
W, STEP, TR = 252, 21, 21
fs.BUF = 47                                          # contracts must survive formation-end + trading window + buffer


def nll(x):
    """AR(1) = exact-discretised OU negative log-likelihood (conditional), profiled; returns nll, c, theta, sigma_eps."""
    a, b = x[:-1], x[1:]; A = np.c_[np.ones_like(a), a]; (k0, c), *_ = np.linalg.lstsq(A, b, rcond=None)
    e = b - k0 - c * a; s2 = e.var(); return 0.5 * len(e) * np.log(s2), c, k0 / (1 - c) if c < 1 else np.nan, np.sqrt(s2)


def fit_mle(P, rng):
    f = lambda v: nll(P @ (v / np.abs(v).sum()))[0]
    best = min((minimize(f, rng.normal(size=P.shape[1]), method="Nelder-Mead", options=dict(maxiter=2000)) for _ in range(8)), key=lambda r: r.fun)
    return best.x / np.abs(best.x).sum()


def fit_mcmc(P, rng, n=2000, warm=1000):
    lp = lambda v: -nll(P @ (v / np.abs(v).sum()))[0] - 0.5 * v @ v
    v = fit_mle(P, rng) * 2; cur, out = lp(v), []
    for it in range(n + warm):
        q = v + 0.05 * rng.normal(size=len(v)); new = lp(q)
        if np.log(rng.random()) < new - cur:
            v, cur = q, new
        if it >= warm:
            out.append(v / np.abs(v).sum())
    return np.array(out)


def run(group, flip_seed=None):
    legs = [(s, k, False, "held") for s, k, _ in GROUPS[group]]; ticks = np.array([t * k for _, k, t in GROUPS[group]])
    S = fs.Spread(legs, "2010-01-01", "2017-12-31")
    F = S.F if flip_seed is None else S.flipped(np.random.default_rng(flip_seed))
    rng = np.random.default_rng(0 if flip_seed is None else flip_seed + 1); rows, X, Y = [], {"mle": [], "mcmc": []}, {"mle": [], "mcmc": []}
    for j in range(0, len(S.i), STEP):
        i = S.i[j]; cols = [c[j] for c in S.cols]
        P = np.column_stack([F[k][i - W + 1:i + TR + 1, cols[k]] * GROUPS[group][k][1] for k in range(len(legs))])
        if not np.isfinite(P).all():
            continue
        Pf, Pt = P[:W], P[W - 1:]
        draws = fit_mcmc(Pf, rng)
        ll = np.array([nll(Pf @ w)[0] for w in draws[::10]])
        for kind, w in (("mle", fit_mle(Pf, rng)), ("mcmc", draws[::10][np.argsort(ll)[len(ll) // 2]])):
            xf, xt = Pf @ w, Pt @ w; _, c, th, se = nll(xf); sd = xf.std(); cost = 2 * np.abs(w) @ ticks
            if not (0 < c < 1):
                continue
            th_d = np.array([nll(Pf @ d)[2] - (Pf @ d)[-1] + xf[-1] for d in draws[::10]]) if kind == "mcmc" else None   # draw centres, same basket level
            for t in range(len(xt) - 1):
                h = min(10, len(xt) - 1 - t); X[kind].append((xt[t] - th) / sd); Y[kind].append((xt[t + h] - xt[t]) / sd / h * 10)
            pos, pnl, n = 0, 0.0, 0
            for t in range(len(xt) - 1):
                dev = xt[t] - th
                if pos == 0 and abs(dev) >= sd and (th_d is None or np.mean(np.sign(xt[t] - th_d) == np.sign(dev)) >= 0.8):
                    pos, entry = -np.sign(dev), xt[t + 1]; n += 1
                elif pos != 0 and (pos * (xt[t] - th) >= 0 or t == len(xt) - 2):
                    pnl += pos * (xt[t + 1] - entry) - cost; pos = 0
            if pos != 0:
                pnl += pos * (xt[-1] - entry) - cost
            rows.append(dict(kind=kind, hl_in=np.log(2) / -np.log(c), pnl=pnl / sd, trades=n))
    R = pd.DataFrame(rows); out = {}
    for kind in ("mle", "mcmc"):
        r = R[R.kind == kind]; x, y = np.array(X[kind]), np.array(Y[kind])
        out[kind] = dict(slope=np.polyfit(x, y, 1)[0], hl_in=r.hl_in.median(), pnl=r.pnl.sum(), trades=r.trades.sum(), windows=len(r))
    return out


if __name__ == "__main__":
    import ou_basket as ob
    L = []; say = lambda s: (print(s), L.append(s))
    for g in GROUPS:
        real = ob.run(g); nul = Parallel(n_jobs=-1)(delayed(ob.run)(g, 1000 + k) for k in range(40))
        for kind in ("mle", "mcmc"):
            r = real[kind]; ns = np.array([n[kind]["slope"] for n in nul]); npnl = np.array([n[kind]["pnl"] for n in nul]); nhl = np.median([n[kind]["hl_in"] for n in nul])
            say(f"{g:7s} {kind:5s}: {r['windows']} windows, in-sample half-life median {r['hl_in']:.1f} sessions (on random walks {nhl:.1f}) | OOS 10-session slope "
                f"{r['slope']:+.3f} (null {ns.mean():+.3f}, z {(r['slope'] - ns.mean()) / ns.std():+.1f}) | {r['trades']} trades, net P&L {r['pnl']:+.1f} formation-sd "
                f"(null {npnl.mean():+.1f}, z {(r['pnl'] - npnl.mean()) / npnl.std():+.1f})")
    (REPO_ROOT / "results" / "20261025_sweep" / "ou_basket.txt").write_text("\n".join(L) + "\n")
