"""Is there TRADABLE mean reversion in fixed-contract futures spreads?  Development years 2010-2017 only.

The OU/Bertram edge is a conditional expectation: a spread `dev` above its centre is expected to move
-(1 - e^{-kappa h}) dev over the next h days. Measured the way a trader could earn it: signal on day t's close,
fill at t+1, change measured inside the same delivery month from t+1 to t+1+h:

    Y = (L[t+1+h] - L[t+1]) / sd,   X = (L[t] - centre) / sd,   b_h = OLS slope of Y on X, pooled over dates

sd is always the held contract's own 252-day sd, so slopes compare across centres. b_h < 0 is reversion (an edge),
~0 a martingale, > 0 a trend.  Centres, fixed before running (DECISIONS 2026-10-12):
  trailing   the held contract's own 252-day mean -- the proposal's construction
  3y level   mean of the held-contract level over the previous 756 days -- a long, stable anchor
  seasonal   same calendar delivery month, same business days to expiry, previous 3 years -- a seasonal anchor
  curve      the same day's contract 12 months later -- the futures curve's own long-run level as the centre
References (the trailing-centre regression is biased under a pure martingale, so it is calibrated, not assumed):
  null       the same panel with each day's increments sign-flipped (one coin per date, shared by every contract):
             same volatility and term structure, no predictability. z = (b - null mean) / null sd.
  OU 20d/60d every contract replaced by an OU path with that half-life and the contract's own daily volatility:
             what the test shows when the reversion the proposal assumes is really there (trailing centre).
  implied    mean of -phi (1 - phi^h) over dates, phi from the 252-day AR(1): the edge the fitted OU promises.
"""
import sys

import numpy as np
import pandas as pd
from spread_data import SPREADS, held, spread

W, LONG, NSUR, DEV = 252, 756, 300, ("2010-01-01", "2017-12-31")
CENTRES = ("trailing", "3y level", "seasonal", "curve")
rng = np.random.default_rng(7)


def roll_stats(L):
    """Mean, sd and AR(1) slope of L[i-W:i] (strictly before i), for every i."""
    c1, c2 = np.concatenate([[0], np.cumsum(L)]), np.concatenate([[0], np.cumsum(L * L)])
    cp = np.concatenate([[0, 0], np.cumsum(L[:-1] * L[1:])])
    i = np.arange(len(L)); ok = (i >= W).astype(int); i0 = np.maximum(i - W, 0); n = np.maximum(i - i0, 1); m = np.maximum(n - 1, 1)
    mu = (c1[i] - c1[i0]) / n
    sd = np.sqrt(np.maximum((c2[i] - c2[i0]) / n - mu ** 2, 1e-12))
    sa, sb, saa, sab = c1[i - ok] - c1[i0], c1[i] - c1[i0 + ok], c2[i - ok] - c2[i0], cp[i] - cp[i0 + ok]
    phi = (sab - sa * sb / m) / np.maximum(saa - sa ** 2 / m, 1e-12)
    return mu, sd, np.clip(phi, 1e-3, 0.9999)


def slope(x, y):
    x = x - x.mean(); return float(x @ (y - y.mean()) / (x @ x))


class Setup:
    """Index arrays into one spread's panel, built once so the data and every surrogate are scored identically."""

    def __init__(self, name, buffer=30, hz=(1, 5, 10, 20)):
        P, B, V = spread(name); A, Bv = P.values, B.values
        self.hz, self.A0, cols = hz, A, list(P.columns)
        col = {M: j for j, M in enumerate(cols)}
        self.rows = [np.flatnonzero(~np.isnan(A[:, j])) for j in range(A.shape[1])]
        hall = held(B, V, buffer); rpos = pd.Series(np.arange(len(P)), P.index)
        self.hr, self.hc = rpos[hall.index].values, np.array([col[M] for M in hall.values])
        bmap = [dict(zip(Bv[r, j].astype(int)[::-1], r[::-1])) for j, r in enumerate(self.rows)]   # bdays -> first row
        S = []
        for k, (t, M) in enumerate(hall.items()):
            if not (pd.Timestamp(DEV[0]) <= t <= pd.Timestamp(DEV[1])) or k < LONG: continue
            j = col[M]; r = self.rows[j]; i = int(np.searchsorted(r, rpos[t]))
            if i < W or i + 1 + max(hz) >= len(r): continue
            b = int(Bv[r[i], j])
            sea = [(bmap[col[M - 12 * y]].get(b, -1), col[M - 12 * y]) if (M - 12 * y) in col else (-1, 0) for y in (1, 2, 3)]
            cur = col.get(M + 12, -1)
            S.append(dict(k=k, j=j, i=i, t=t, sr=[a for a, _ in sea], sc=[c for _, c in sea], cc=cur))
        self.n = len(S); self.year = np.array([s["t"].year for s in S])
        self.j = np.array([s["j"] for s in S]); self.i = np.array([s["i"] for s in S]); self.k = np.array([s["k"] for s in S])
        self.rt = np.array([self.rows[s["j"]][s["i"]] for s in S])
        self.rt1 = np.array([self.rows[s["j"]][s["i"] + 1] for s in S])
        self.rth = {h: np.array([self.rows[s["j"]][s["i"] + 1 + h] for s in S]) for h in hz}
        self.sr, self.sc = np.array([s["sr"] for s in S]), np.array([s["sc"] for s in S])
        self.cc = np.array([s["cc"] for s in S])

    def score(self, A):
        mu, sd, ph = np.empty(self.n), np.empty(self.n), np.empty(self.n)
        for j in np.unique(self.j):
            q = self.j == j; m, s, p = roll_stats(A[self.rows[j], j]); mu[q], sd[q], ph[q] = m[self.i[q]], s[self.i[q]], p[self.i[q]]
        H = np.concatenate([[0], np.cumsum(A[self.hr, self.hc])])
        sea = np.where(self.sr >= 0, A[np.maximum(self.sr, 0), self.sc], np.nan)
        sea = np.where(np.isfinite(sea).sum(1) >= 2, np.nanmean(np.where(np.isfinite(sea), sea, np.nan), 1), np.nan)
        cur = np.where(self.cc >= 0, A[self.rt, np.maximum(self.cc, 0)], np.nan)
        cen = {"trailing": mu, "3y level": (H[self.k] - H[self.k - LONG]) / LONG, "seasonal": sea, "curve": cur}
        Lt, out = A[self.rt, self.j], {}
        for h in self.hz:
            Y = (A[self.rth[h], self.j] - A[self.rt1, self.j]) / sd
            for c, v in cen.items():
                X = (Lt - v) / sd; ok = np.isfinite(X) & np.isfinite(Y)
                out[c, h] = slope(X[ok], Y[ok]) if ok.sum() > 50 else np.nan
                out["n", c] = int(ok.sum())
            out["implied", h] = float(np.mean(-ph * (1 - ph ** h)))
            X = (Lt - mu) / sd
            for y in np.unique(self.year):
                q = self.year == y; out["year", y, h] = slope(X[q], Y[q])
        out["hl"] = float(np.median(np.log(2) / -np.log(ph)))
        return out

    def flipped(self, coin):
        A = self.A0.copy()
        for j, r in enumerate(self.rows):
            if len(r) > 1: v = self.A0[r, j]; A[r, j] = v[0] + np.concatenate([[0], np.cumsum(coin[r[1:]] * np.diff(v))])
        return A

    def ou(self, hl):
        p, A = np.exp(-np.log(2) / hl), self.A0.copy()
        for j, r in enumerate(self.rows):
            if len(r) < 3: continue
            v = self.A0[r, j]; s = np.std(np.diff(v)) / np.sqrt(2 * (1 - p)); x = np.empty(len(r)); x[0] = rng.normal(0, s)
            e = rng.normal(0, s * np.sqrt(1 - p * p), len(r))
            for t in range(1, len(r)): x[t] = p * x[t - 1] + e[t]
            A[r, j] = v.mean() + x
        return A


def run(name, buffer=30, hz=(1, 5, 10, 20), centres=CENTRES):
    st = Setup(name, buffer, hz); d = st.score(st.A0)
    nul = [st.score(st.flipped(rng.choice([-1.0, 1.0], st.A0.shape[0]))) for _ in range(NSUR)]
    ou = {hl: st.score(st.ou(hl)) for hl in (20, 60)}
    rows = []
    for c in centres:
        for h in hz:
            nv = np.array([x[c, h] for x in nul]); nv = nv[np.isfinite(nv)]
            rows.append(dict(spread=name, centre=c, h=h, n=d["n", c], b=d[c, h], null_mean=nv.mean(), null_sd=nv.std(),
                             z=(d[c, h] - nv.mean()) / nv.std(), ou20=ou[20][c, h], ou60=ou[60][c, h], implied=d["implied", h], hl=d["hl"]))
    yrs = []
    for y in np.unique(st.year):
        for h in (hz[1], hz[-1]):
            nv = np.array([x["year", y, h] for x in nul])
            yrs.append(dict(spread=name, year=y, h=h, b=d["year", y, h], z=(d["year", y, h] - nv.mean()) / nv.std()))
    return pd.DataFrame(rows), pd.DataFrame(yrs)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "."
    R, Y = [], []
    for nm in SPREADS:
        r, y = run(nm); R.append(r); Y.append(y); print(r.round(4).to_string(index=False), flush=True)
    for nm in ("gasoline crack", "distillate crack"):                          # Bertram legs last ~50 days: longer horizons
        r, _ = run(nm, buffer=70, hz=(20, 40, 60), centres=("trailing",)); r["spread"] += " (long h)"; R.append(r)
        print(r.round(4).to_string(index=False), flush=True)
    pd.concat(R).to_csv(f"{out}/slopes.csv", index=False); pd.concat(Y).to_csv(f"{out}/by_year.csv", index=False)
