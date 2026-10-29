"""Ground-truth simulation: window, decayed and moving-centre posteriors, a particle filter and oracles (pre-registered, DECISIONS 2026-10-24).

Worlds W1-W4, estimators and scores exactly as pre-registered there. Every estimator is refit on the same anchors (every 5 sessions) and
returns 400 joint draws of (kappa, s, tau, centre at the anchor); everything downstream (point policy, gate, predictive) reads only those draws.
Usage: python truth_sim.py [paths]       outputs results/20261024_truth_sim/{anchors.parquet, trades.parquet, shift.parquet, report.txt}
"""
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from numba import njit

from ouspread.core.bertram import m_star
from ouspread.core.ou import decay_weights, gap_stats
from ouspread.data.pull import REPO_ROOT
from ouspread.models import moving_centre as mc

LN2, ND, HOLD, STOP, Y = np.log(2), 400, 20, 4.0, 252
OUTD = REPO_ROOT / "results" / "20261024_truth_sim"


# ------------------------------------------------------------------ worlds: x, true centre, kappa_t, s_t (W4: daily vol instead)
def reflect(z, lo, hi):
    z = (z - lo) % (2 * (hi - lo)); return lo + np.where(z > hi - lo, 2 * (hi - lo) - z, z)


def ou_tv(kap, s, rng):
    chi = np.empty(len(kap)); chi[0] = rng.normal(0, s[0]); phi = np.exp(-kap)
    e = rng.standard_normal(len(kap)) * s * np.sqrt(1 - phi ** 2)
    for t in range(1, len(kap)):
        chi[t] = phi[t] * chi[t - 1] + e[t]
    return chi


def world(name, rng, n=2030, step=0.0):
    k = np.full(n, LN2 / 40); s = np.ones(n); mu = np.zeros(n); sw = np.zeros(n, int)       # sw: session of the current regime's start
    if name == "W2":
        mu = np.cumsum(rng.normal(0, 1 / np.sqrt(Y), n))
        k = LN2 / np.exp(reflect(np.log(40) + np.cumsum(rng.normal(0, 0.5 / np.sqrt(Y), n)), np.log(10), np.log(160)))
        s = np.exp(reflect(np.cumsum(rng.normal(0, 0.3 / np.sqrt(Y), n)), np.log(0.5), np.log(2)))
    elif name == "W3":
        t, m, h, sc = 0, 0.0, 40.0, 1.0
        while t < n:
            d = max(1, int(rng.exponential(500))); k[t:t + d], s[t:t + d], mu[t:t + d], sw[t:t + d] = LN2 / h, sc, m, t; t += d
            m += rng.normal(0, 2) * sc; h = np.exp(rng.uniform(np.log(20), np.log(120))); sc = float(np.exp(reflect(np.log(sc) + rng.normal(0, 0.3), np.log(0.5), np.log(2))))
    elif name == "W4":
        tau = 300 - np.arange(300); vol = np.sqrt(0.47 ** 2 + (np.exp(-LN2 / 75 * tau) * 0.88) ** 2)
        return dict(x=15 + np.cumsum(rng.standard_normal(300) * vol), vol=vol)
    mu = mu + step * (np.arange(n) >= 1500)
    return dict(x=mu + ou_tv(k, s, rng), mu=mu, k=k, s=s, sw=sw)


# ------------------------------------------------------------------ estimators -> draws (kappa, s, tau, mu) at the window's last session
def grid_draws(x, s_dev, rng, rg):
    return np.c_[mc.draws(mc.posterior(x, s_dev=s_dev, rg=rg), ND, rng)]


def decayed(x, hl, s_dev, rng):
    """Decay-weighted exact-likelihood quasi-posterior (Config decay 'all'); centre and s integrated in closed form / Laplace."""
    st = gap_stats(x, None, decay_weights(len(x), hl)); w0 = st["w0"]; (N, Sa, Sb, Saa, Sbb, Sab), = st["by_gap"].values()
    kk = LN2 / np.exp(mc.LOGH); f = np.exp(-kk); c, g = 1 - f * f, 1 - f
    A, B = w0 + N * g * g / c, g * (Sb - f * Sa) / c; C, L, W = (Sbb - 2 * f * Sab + f * f * Saa) / c, N * np.log(c), w0 + N
    s2 = (C - B * B / A) / (W - 1); lp = -0.5 * ((W - 1) * np.log(s2) + L + np.log(A)) - 0.5 * (0.5 * np.log(s2 / s_dev ** 2) / 1.5) ** 2
    p = np.exp(lp - lp.max()); i = rng.choice(len(p), ND, p=p / p.sum())
    lh = mc.LOGH[i] + (mc.LOGH[1] - mc.LOGH[0]) * (rng.random(ND) - 0.5); s = np.exp(0.5 * np.log(s2[i]) + rng.standard_normal(ND) / np.sqrt(2 * (W - 1)))
    return np.c_[LN2 / np.exp(np.clip(lh, 0, mc.LOGH[-1])), s, np.zeros(ND), B[i] / A[i] + st["shift"] + s / np.sqrt(A[i]) * rng.standard_normal(ND)]


@njit(cache=True)
def rbpf(x, n_p, sd_lh, sd_ls, tau, s_dev, rec, nd, seed):
    """Particles over (log h, log s) random walks; an exact Kalman filter over (centre, stretch) inside each. Returns nd draws at each rec index."""
    np.random.seed(seed)
    lh = np.random.uniform(0.0, np.log(2000.0), n_p); ls = np.log(s_dev) + 1.5 * np.random.standard_normal(n_p)
    s2 = np.exp(2 * ls); m0 = np.full(n_p, x[0]); m1 = np.zeros(n_p); a = s2.copy(); b = -s2; c = s2.copy(); lw = np.zeros(n_p)
    out = np.empty((len(rec), nd, 4)); r = 0
    for t in range(1, len(x)):
        lh = np.minimum(np.maximum(lh + sd_lh * np.random.standard_normal(n_p), 0.0), np.log(2000.0)); ls += sd_ls * np.random.standard_normal(n_p)
        phi = np.exp(-np.log(2.0) / np.exp(lh)); s2 = np.exp(2 * ls)
        m1 = phi * m1; a = a + tau * tau; b = phi * b; c = phi * phi * c + s2 * (1 - phi * phi)
        u = a + b; w = b + c; S = u + w; v = x[t] - m0 - m1
        lw += -0.5 * (np.log(S) + v * v / S); m0 = m0 + u * v / S; m1 = m1 + w * v / S
        a, b, c = a - u * u / S, b - u * w / S, c - w * w / S
        wt = np.exp(lw - lw.max()); wt /= wt.sum()
        if r < len(rec) and t == rec[r]:
            cw = np.cumsum(wt)
            for j in range(nd):
                i = min(np.searchsorted(cw, np.random.random()), n_p - 1)
                out[r, j, 0] = np.log(2.0) / np.exp(lh[i]); out[r, j, 1] = np.exp(ls[i]); out[r, j, 2] = tau
                out[r, j, 3] = m0[i] + np.sqrt(max(a[i], 0.0)) * np.random.standard_normal()
            r += 1
        if 1.0 / np.sum(wt * wt) < n_p / 2:
            cw = np.cumsum(wt); u0 = np.random.random() / n_p; idx = np.empty(n_p, np.int64)
            for j in range(n_p):
                idx[j] = min(np.searchsorted(cw, u0 + j / n_p), n_p - 1)
            lh, ls, m0, m1, a, b, c = lh[idx], ls[idx], m0[idx], m1[idx], a[idx], b[idx], c[idx]; lw = np.zeros(n_p)
    return out


def oracle_theta(xw, k, s, r_rel, rng):
    q, L, n, m, va, *_ = mc.kf(xw, np.ones(len(xw)), k, r_rel) if len(xw) > 1 else (0, 0, 0, xw[0], 1 / (1 - np.exp(-2 * k)))
    va = va * s * s * (1 - np.exp(-2 * k))
    return np.c_[np.full(ND, k), np.full(ND, s), np.full(ND, r_rel * s / np.sqrt(Y)), m + np.sqrt(va) * rng.standard_normal(ND)]


# ------------------------------------------------------------------ scoring
def reach(draws, X, target, q, rng, vol=None):
    """Posterior-predictive P(X reaches `target` within 21 sessions); vol = known martingale vols (W4 truth)."""
    k, s, tau, mu = draws.T; phi = np.exp(-k); chi, m, hit = X - mu, mu.copy(), np.zeros(len(k), bool)
    for j in range(21):
        if vol is None:
            chi = phi * chi + s * np.sqrt(1 - phi ** 2) * rng.standard_normal(len(k)); m = m + tau * rng.standard_normal(len(k)); x = m + chi
        else:
            X = X + vol[j] * rng.standard_normal(len(k)); x = X
        hit |= q * (x - target) >= 0
    return hit.mean()


def run_path(wname, seed, step=0.0):
    rng = np.random.default_rng(seed); W = world(wname, rng, step=step); x = W["x"]; crack = wname == "W4"
    c, s_dev = (0.05, 2.5) if crack else (0.02, 1.0)
    t0, t1 = (252, 275) if crack else (1000, 2000); anchors = np.arange(t0, t1, 5)
    pf = rbpf(x, 2000, 0.5 / np.sqrt(Y), 0.3 / np.sqrt(Y), s_dev / np.sqrt(Y), s_dev, anchors, ND, seed % (2 ** 31))
    D = {}
    for ai, a in enumerate(anchors):
        w252, w1000 = x[a - 251:a + 1], x[max(0, a - 999):a + 1]
        D["WIN252", a] = grid_draws(w252, s_dev, rng, [0.0]); D["DEC252", a] = decayed(w252, 126, s_dev, rng)
        D["MC252", a] = grid_draws(w252, s_dev, rng, mc.RGRID); D["RBPF", a] = pf[ai]
        if not crack:
            D["WIN1000", a] = grid_draws(w1000, s_dev, rng, [0.0]); D["MC1000", a] = grid_draws(w1000, s_dev, rng, mc.RGRID)
            k, s = W["k"][a], W["s"][a]
            xw = x[max(W["sw"][a], a - 999):a + 1] if wname == "W3" else w1000
            D["O-theta", a] = oracle_theta(xw, k, s, (1 / s) if wname == "W2" else 0.0, rng)
            D["O-state", a] = np.tile([k, s, (1 / np.sqrt(Y)) if wname == "W2" else 0.0, W["mu"][a]], (ND, 1))
    if step:                                                    # step-shift experiment: centre estimates only
        return [dict(world=f"step{step:g}", path=seed, anchor=a, est=e, mu_hat=np.median(D[e, a][:, 3])) for (e, a) in D]
    rows = []
    for (e, a), d in D.items():
        mh, sh, hh = np.median(d[:, 3]), np.median(d[:, 1]), np.median(LN2 / d[:, 0]); X = x[a]; m0 = float(m_star(sh, c))
        row = dict(world=wname, path=seed, anchor=a, est=e, X=X, mu_hat=mh, s_hat=sh, h_hat=hh, r_mean=np.mean(d[:, 2]) * np.sqrt(Y) / sh)
        if not crack:
            row |= dict(mu=W["mu"][a], s=W["s"][a], h=LN2 / W["k"][a], mu_cov=np.quantile(d[:, 3], .05) <= W["mu"][a] <= np.quantile(d[:, 3], .95),
                        h_cov=np.quantile(LN2 / d[:, 0], .05) <= LN2 / W["k"][a] <= np.quantile(LN2 / d[:, 0], .95))
        if abs(X - mh) >= m0 and a + 21 < len(x):
            q = np.sign(mh - X); tgt = X + (mh - X) / 2
            row |= dict(pred=reach(d, X, tgt, q, rng), hit=bool(np.any(q * (x[a + 1:a + 22] - tgt) >= 0)))
            if crack:
                row["pred_true"] = reach(d, X, tgt, q, rng, vol=W["vol"][a + 1:a + 22])
        rows.append(row)
    return rows, trade(x, D, anchors, c, crack, wname, seed, W)


def trade(x, D, anchors, c, crack, wname, seed, W):
    """The proposal's rule on each estimator's draws: point policy (posterior medians) and gate policy (p >= 0.8, U <= 0.4)."""
    out, ests = [], sorted({e for e, _ in D})
    for e in ests:
        for pol in (("point",) if e == "O-state" else ("point", "gate")):
            if crack and e == "O-state":
                continue
            pos, i, last = None, anchors[0], 274 if crack else anchors[-1] + 4
            while i <= (last if pos is None else len(x) - 2):
                if pos is None:
                    if i > last:
                        break
                    a = anchors[anchors <= i][-1]; d = D[e, a]; mh, sh = np.median(d[:, 3]), np.median(d[:, 1]); X = x[i]; m0 = float(m_star(sh, c)); dev = X - mh
                    ok = m0 <= abs(dev) < STOP * sh
                    if ok and pol == "gate":
                        m = m_star(d[:, 1], c); p = np.mean(X <= d[:, 3] - m) if dev < 0 else np.mean(X >= d[:, 3] + m)
                        ok = p >= 0.8 and np.std(m) / np.mean(m) <= 0.4
                    if ok:
                        pos = dict(q=-np.sign(dev), mu=mh, m0=m0, s0=sh, fill=i + 1, entry=x[i + 1]); i += 2; continue
                    i += 1
                else:
                    v = i; X = x[v] - pos["mu"]; held = v - pos["fill"]
                    why = ("profit" if pos["q"] * X >= pos["m0"] else "stop" if -pos["q"] * X >= STOP * pos["s0"] else "timeout" if held >= HOLD - 1
                           else "delivery" if crack and (300 - v) - 1 <= 5 else None)
                    if why:
                        out.append(dict(world=wname, path=seed, est=e, policy=pol, net=pos["q"] * (x[v + 1] - pos["entry"]) - c, held=v + 1 - pos["fill"], why=why))
                        pos = None; i = v + 2; continue
                    i += 1
    return out


# ------------------------------------------------------------------ report
def report(A, T, S):
    L = []; say = lambda s: (print(s), L.append(s))
    for wn in ("W1", "W2", "W3", "W4"):
        a, t = A[A.world == wn], T[T.world == wn]; npath = a.path.nunique(); say(f"\n===== {wn}: {npath} paths =====")
        for e in ["O-state", "O-theta", "WIN252", "DEC252", "MC252", "WIN1000", "MC1000", "RBPF"]:
            ae = a[a.est == e]
            if ae.empty:
                continue
            line = f"{e:8s}"
            if wn != "W4":
                err = (ae.mu_hat - ae.mu) / ae.s
                line += (f" | centre RMSE {np.sqrt(np.mean(err ** 2)):.2f}s cov90 {ae.mu_cov.astype(float).mean():.2f} | |log err| h {np.median(np.abs(np.log(ae.h_hat / ae.h))):.2f}"
                         f" s {np.median(np.abs(np.log(ae.s_hat / ae.s))):.2f} cov90(h) {ae.h_cov.astype(float).mean():.2f}")
            sig = ae.dropna(subset=["pred"])
            if len(sig) > 20:
                b = np.polyfit(sig.pred, sig.hit.astype(float), 1)[0] if sig.pred.std() > 1e-6 else np.nan
                line += f" | P(half in 20): pred {sig.pred.mean():.2f} real {sig.hit.mean():.2f} Brier {np.mean((sig.pred - sig.hit) ** 2):.3f} slope {b:+.2f} (n {len(sig)})"
                if wn == "W4":
                    line += f" truth-pred {sig.pred_true.mean():.2f}"
            if e.startswith("MC"):
                line += f" | post. mean r {ae.r_mean.mean():.2f}"
            say(line)
        say("  P&L (s units; W4 $/bbl) -- trades/path, net/trade (se), total/path, paired vs WIN252 per path (se):")
        for (e, pol), te in t.groupby(["est", "policy"]):
            tot = te.groupby("path").net.sum().reindex(sorted(a.path.unique()), fill_value=0.0)
            b = t[(t.est == "WIN252") & (t.policy == pol)].groupby("path").net.sum().reindex(tot.index, fill_value=0.0)
            dif = tot - b
            say(f"    {e:8s} {pol:5s}: {len(te) / npath:5.1f} trades, {te.net.mean():+.3f} ({te.net.std() / np.sqrt(len(te)):.3f}), {tot.mean():+.2f}/path, "
                f"vs WIN252 {dif.mean():+.2f} ({dif.std() / np.sqrt(len(dif)):.2f}); exits " + " ".join(f"{k[:4]} {v:.0%}" for k, v in te.why.value_counts(normalize=True).items()))
    if S is not None and len(S):
        say("\n===== step shift of delta s at trading session 500 (W1, half-life 40): sessions until the across-path median centre covers half the step =====")
        for wn, s in S.groupby("world"):
            dlt = float(wn[4:]); line = f"delta {dlt:g}:"
            for e, se in s.groupby("est"):
                med = se.groupby("anchor").mu_hat.median() / dlt; after = med[med.index >= 1500]; hit = after[after >= 0.5]
                line += f"  {e} {('>' + str(after.index[-1] - 1500)) if hit.empty else hit.index[0] - 1500}"
            say(line)
    (OUTD / "report.txt").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    P = int(sys.argv[1]) if len(sys.argv) > 1 else 100; OUTD.mkdir(parents=True, exist_ok=True)
    jobs = [(w, 1000 * i + j) for j, w in enumerate(("W1", "W2", "W3")) for i in range(P)] + [("W4", 10 ** 6 + i) for i in range(4 * P)]
    res = Parallel(n_jobs=-1, verbose=5)(delayed(run_path)(w, s) for w, s in jobs)
    A = pd.DataFrame([r for rows, _ in res for r in rows]); T = pd.DataFrame([r for _, tr in res for r in tr])
    sh = Parallel(n_jobs=-1, verbose=5)(delayed(run_path)("W1", 7 * 10 ** 6 + 1000 * k + i, step=d) for k, d in enumerate((1.0, 2.0, 4.0)) for i in range(P))
    S = pd.DataFrame([r for rows in sh for r in rows])
    A.to_parquet(OUTD / "anchors.parquet"); T.to_parquet(OUTD / "trades.parquet"); S.to_parquet(OUTD / "shift.parquet"); report(A, T, S)
