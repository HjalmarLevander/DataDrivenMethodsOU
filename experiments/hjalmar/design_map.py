"""Design map: on a TRUE OU, where does the proposal's setup earn, and where does the posterior machinery add? (pre-registered, DECISIONS 2026-10-25, part C)

Grid half-life x c/(sqrt2 s); window 252, refit every 5, hold <= 20, stop 4 s. Policies: oracle (true centre and s), WIN252 point (posterior medians),
WIN252 band gate (p >= 0.8, U <= 0.4), z = 2 on the window mean and sd (exit at the mean). P&L in s per 1000 sessions.
Usage: python design_map.py
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from ouspread.core.bertram import m_star
from ouspread.data.pull import REPO_ROOT
from ouspread.models import moving_centre as mc

HL, CH, NP, HOLD = (5, 10, 20, 40, 80), (0.01, 0.1, 0.3, 1.0), 60, 20


def path(h, rng, n=2030):
    phi = np.exp(-np.log(2) / h); x = np.empty(n); x[0] = rng.normal(); e = rng.normal(0, np.sqrt(1 - phi ** 2), n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return x


def trade(x, fits, c, kind):
    """fits[a] = (centre, entry band, s for the stop, gate draws or None, exit target sign): one bundle, fill next session, frozen exits."""
    anchors = np.array(sorted(fits)); i, pos, out = anchors[0], None, []
    while i < len(x) - 2:
        if pos is None:
            if i > anchors[-1] + 4:
                break
            mu, m, s, g = fits[anchors[anchors <= i][-1]]; dev = x[i] - mu; ok = m <= abs(dev) < 4 * s
            if ok and g is not None:
                gm, gs = g; mm = m_star(gs, c); p = np.mean(x[i] <= gm - mm) if dev < 0 else np.mean(x[i] >= gm + mm)
                ok = p >= 0.8 and np.std(mm) / np.mean(mm) <= 0.4
            if ok:
                tgt = 0.0 if kind == "z2" else m                                   # z = 2 exits at the mean; Bertram at the far boundary
                pos = dict(q=-np.sign(dev), mu=mu, tgt=tgt, s=s, fill=i + 1, entry=x[i + 1]); i += 2; continue
            i += 1
        else:
            X = x[i] - pos["mu"]
            if pos["q"] * X >= pos["tgt"] or -pos["q"] * X >= 4 * pos["s"] or i - pos["fill"] >= HOLD - 1:
                out.append(pos["q"] * (x[i + 1] - pos["entry"]) - c); pos = None; i += 2; continue
            i += 1
    return out


def cell(h, ch, seed):
    rng = np.random.default_rng(seed); x = path(h, rng); c = ch * np.sqrt(2); anchors = range(1000, 2000, 5); F = {k: {} for k in ("oracle", "point", "gate", "z2")}
    for a in anchors:
        w = x[a - 251:a + 1]; k, s, _, mu = mc.draws(mc.posterior(w, rg=[0.0]), 400, rng); ms, sm = np.median(mu), np.median(s)
        F["oracle"][a] = (0.0, float(m_star(1.0, c)), 1.0, None); F["point"][a] = (ms, float(m_star(sm, c)), sm, None)
        F["gate"][a] = (ms, float(m_star(sm, c)), sm, (mu, s)); F["z2"][a] = (w.mean(), 2 * w.std(), w.std(), None)
    return [dict(h=h, chat=ch, path=seed, policy=p, pnl=sum(t), trades=len(t)) for p in F for t in [trade(x, F[p], c, p)]]


if __name__ == "__main__":
    import design_map as dm
    rows = [r for rs in Parallel(n_jobs=-1)(delayed(dm.cell)(h, ch, 10000 * i + 100 * j + p) for i, h in enumerate(HL) for j, ch in enumerate(CH) for p in range(NP)) for r in rs]
    D = pd.DataFrame(rows); g = D.groupby(["h", "chat", "policy"]).agg(pnl=("pnl", "mean"), se=("pnl", lambda v: v.std() / np.sqrt(len(v))), trades=("trades", "mean")).reset_index()
    L = ["P&L per 1000 sessions in units of s (SE), trades in brackets; window 252, hold <= 20. Oracle knows the centre and s."]
    for ch in CH:
        L.append(f"\nc/(sqrt2 s) = {ch}:   " + "  ".join(f"{p:>22s}" for p in ("oracle", "point", "gate", "z2")))
        for h in HL:
            r = g[(g.h == h) & (g.chat == ch)].set_index("policy")
            L.append(f"  half-life {h:3d}:   " + "  ".join(f"{r.pnl[p]:+8.2f} ({r.se[p]:.2f}) [{r.trades[p]:4.0f}]" for p in ("oracle", "point", "gate", "z2")))
    print("\n".join(L)); out = REPO_ROOT / "results" / "20261025_sweep"; D.to_csv(out / "design_map.csv", index=False); (out / "design_map.txt").write_text("\n".join(L) + "\n")
