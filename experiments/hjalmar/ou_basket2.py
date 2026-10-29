"""OU baskets: frozen weights on futures and the paper's stock groups, head-to-head with z-rules (pre-registered, DECISIONS 2026-10-25).
Usage: python ou_basket2.py"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import minimize

import futures_sweep as fs
from ou_basket import GROUPS as FUT, nll
from ouspread.data.pull import RAW_DIR, REPO_ROOT

W, TR, KS = 252, 21, (0.5, 0.75, 1.0, 1.25, 1.5)
STK = {"large caps": [90319, 22111, 57665, 43449, 77702], "oil majors": [11850, 14541, 13928, 85269]}
fs.BUF = 47


def windows_futures(group, start, end, flip):
    S = fs.Spread([(s, k, False, "held") for s, k, _ in FUT[group]], start, end); F = S.F if flip is None else S.flipped(np.random.default_rng(flip))
    tk = np.array([t * k for _, k, t in FUT[group]])
    for j in range(0, len(S.i), TR):
        i = S.i[j]; P = np.column_stack([F[k][i - W + 1:i + TR + 1, S.cols[k][j]] * FUT[group][k][1] for k in range(len(tk))])
        if np.isfinite(P).all():
            yield P, np.tile(2 * tk, (len(P), 1))


_EQ = {}
def windows_stocks(group, start, end, flip):
    if "R" not in _EQ:
        d = pd.read_parquet(RAW_DIR / "equity" / "daily.parquet", columns=["permno", "date", "ret", "prc", "bid", "ask"]); d["date"] = pd.to_datetime(d.date)
        d = d[(d.date >= "2000-01-01") & (d.date <= "2012-12-31")]; d["qs"] = ((d.ask - d.bid) / ((d.ask + d.bid) / 2)).where(d.ask > d.bid).clip(upper=0.05)
        _EQ["R"] = d.pivot(index="date", columns="permno", values="ret"); _EQ["Q"] = d.pivot(index="date", columns="permno", values="qs")
    R = _EQ["R"][STK[group]]; Q = _EQ["Q"][STK[group]].reindex(R.index).fillna(0.002)
    lr = np.log1p(R.astype(float))
    if flip is not None:
        lr = lr.mul(np.random.default_rng(flip).choice([-1.0, 1.0], len(lr)), axis=0)
    D = R.index; i0, i1 = D.searchsorted(pd.Timestamp(start)), D.searchsorted(pd.Timestamp(end), "right")
    for i in range(max(i0, W - 1), i1 - TR - 1, TR):
        seg = lr.iloc[i - W + 1:i + TR + 1]
        if seg.isna().any().any():
            continue
        P = 100 * np.exp(seg.cumsum().values); yield P, Q.iloc[i - W + 1:i + TR + 1].values * P


def fit(Ps, costs, rng, mcmc=False):
    """Weights minimising summed OU NLL over formation matrices Ps, |w|_1 = 1, with the variance floor; MCMC returns draws."""
    def f(v):
        w = v / np.abs(v).sum(); sd = np.median([np.std(P @ w) for P in Ps]); c = np.median([np.abs(w) @ C.mean(0) for C in costs])
        return np.inf if sd < 10 * c else sum(nll(P @ w)[0] for P in Ps)
    best = min((minimize(f, rng.normal(size=Ps[0].shape[1]), method="Nelder-Mead", options=dict(maxiter=1500)) for _ in range(8)), key=lambda r: r.fun)
    w = best.x / np.abs(best.x).sum()
    if not mcmc or not np.isfinite(best.fun):
        return w, None
    v, cur, out = w * 2, -best.fun - 2 * w @ w, []
    for it in range(1500):
        q = v + 0.05 * rng.normal(size=len(v)); new = -f(q) - 0.5 * q @ q
        if np.log(rng.random()) < new - cur:
            v, cur = q, new
        if it >= 500 and it % 5 == 0:
            out.append(v / np.abs(v).sum())
    D = np.array(out); ll = np.array([f(d * 2) for d in D]); return D[np.argsort(ll)[len(ll) // 2]], D


def trade(x, ref, sd, cost, k, theta_draws=None):
    pos, g, c, n = 0, 0.0, 0.0, 0
    for t in range(len(x) - 1):
        dev = x[t] - ref
        if pos == 0 and abs(dev) >= k * sd and (theta_draws is None or np.mean(np.sign(x[t] - theta_draws) == np.sign(dev)) >= 0.8):
            pos, entry, n = -np.sign(dev), x[t + 1], n + 1; c += cost
        elif pos != 0 and (pos * (x[t] - ref) >= 0 or t == len(x) - 2):
            g += pos * (x[t + 1] - entry); pos = 0
    return g / sd, c / sd, n


def run(src, group, design, kind, flip=None, seed=0):
    rng = np.random.default_rng(seed); gen = windows_futures if src == "fut" else windows_stocks
    span = {("fut", "frozen"): ("2010-01-01", "2017-12-31"), ("fut", "rolling"): ("2010-01-01", "2017-12-31"),
            ("stk", "frozen"): ("2007-01-01", "2012-12-31"), ("stk", "rolling"): ("2002-01-01", "2012-12-31")}[src, design]
    if design == "frozen":
        pre = ("2006-10-01", "2009-12-31") if src == "fut" else ("2001-01-01", "2006-12-31")
        F = list(gen(group, *pre, flip)); F = F[::6] if src == "fut" else F[::6]
        w0, D0 = fit([P[:W] for P, _ in F], [C[:W] for _, C in F], rng, kind == "mcmc")
    rows = []
    for P, C in gen(group, *span, flip):
        Pf, Pt = P[:W], P[W - 1:]
        w, D = (w0, D0) if design == "frozen" else fit([Pf], [C[:W]], rng, kind == "mcmc")
        xf, xt = Pf @ w, Pt @ w; _, cc, th, _ = nll(xf); sd = xf.std(); cost = np.abs(w) @ C[W - 1:].mean(0)
        if not (0 < cc < 1) or not np.isfinite(th):
            continue
        thd = None if D is None else np.array([nll(Pf @ d)[2] + (xf[-1] - (Pf @ d)[-1]) for d in D[::4]])
        r = dict(ou=trade(xt, th, sd, cost, 1.0, thd), z2=trade(xt, xf.mean(), sd, cost, 2.0))
        r |= {f"z{k}": trade(xt, xf.mean(), sd, cost, k) for k in KS}; rows.append(r)
    return rows


def summary(rows):
    get = lambda key, i: np.array([r[key][i] for r in rows]); out = {}
    for key in ["ou", "z2"] + [f"z{k}" for k in KS]:
        g, c, n = get(key, 0), get(key, 1), get(key, 2); out[key] = dict(net=(g - c).sum(), gross=g.sum(), cost=c.sum(), n=int(n.sum()), per=(g - c))
    m = min((f"z{k}" for k in KS), key=lambda k: abs(out[k]["n"] - out["ou"]["n"])); out["match"] = m
    for ref in ("z2", m):
        d = out["ou"]["per"] - out[ref]["per"]; out[f"diff_{ref}"] = (d.sum(), d.mean() / (d.std() / np.sqrt(len(d))) if d.std() > 0 else 0.0)
    return out


if __name__ == "__main__":
    import ou_basket2 as ob
    cells = [("fut", g, des, k) for g in FUT for des in ("frozen", "rolling") for k in ("mle", "mcmc")] + [("stk", g, des, k) for g in STK for des in ("rolling", "frozen") for k in ("mle", "mcmc")]
    L = []; say = lambda s: (print(s, flush=True), L.append(s))
    say("units: formation-sd of the basket, summed over windows. diff = OU minus rule, summed (per-window paired t).")
    for cell in cells:
        real = ob.summary(ob.run(*cell)); nul = [ob.summary(r) for r in Parallel(n_jobs=-1)(delayed(ob.run)(*cell, 500 + s, s) for s in range(20)) if r]
        o, m = real["ou"], real["match"]; dnm = np.array([n[f"diff_{n['match']}"][0] for n in nul]); dn2 = np.array([n["diff_z2"][0] for n in nul])
        say(f"{cell[0]} {cell[1]:10s} {cell[2]:7s} {cell[3]:4s} | OU: {o['n']:3d} trades gross {o['gross']:+6.1f} cost {o['cost']:5.1f} net {o['net']:+6.1f} | "
            f"z2: {real['z2']['n']:3d} trades net {real['z2']['net']:+6.1f} | OU-z2 {real['diff_z2'][0]:+6.1f} (t {real['diff_z2'][1]:+.1f}; null {dn2.mean():+.1f}) | "
            f"matched {m} ({real[m]['n']} trades, net {real[m]['net']:+.1f}): OU-matched {real['diff_' + m][0]:+6.1f} (t {real['diff_' + m][1]:+.1f}; null {dnm.mean():+.1f} sd {dnm.std():.1f})")
    (REPO_ROOT / "results" / "20261025_sweep" / "ou_basket2.txt").write_text("\n".join(L) + "\n")
