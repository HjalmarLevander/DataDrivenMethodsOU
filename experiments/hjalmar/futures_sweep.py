"""Futures sweep: does ANY spread in the Datastream pull have tradable mean reversion? (pre-registered, DECISIONS 2026-10-25, part A)

Each leg holds one fixed contract over a date's whole window and outcome (never differenced across contracts). Statistic: slope of the next-h-session
change (fill t+1) on the deviation from the trailing mean, both in trailing-sd units (reversion.py), z against sign-flipped increments.
Usage: python futures_sweep.py [start end] [names...]     default 2010-01-01 2017-12-31, all spreads
"""
import sys
from functools import lru_cache

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from ouspread.data.pull import RAW_DIR, REPO_ROOT

CODE = {"NQ": 323, "LBS": 361, "ZL": 456, "ES": 1381, "BRN": 1575, "G": 1576, "CC": 1980, "CL": 1986, "CT": 1992, "GC": 2020, "HG": 2026,
        "HO": 2029, "OJ": 2036, "KC": 2038, "NG": 2060, "PA": 2065, "PL": 2074, "RB": 2091, "SB": 2104, "SI": 2108, "LE": 2675, "HE": 2676,
        "ZF": 2680, "ZN": 2682, "6E": 2683, "6C": 2776, "6S": 2807, "6J": 2846, "ZC": 3247, "GF": 3250, "DC": 3255, "ZM": 3256, "ZO": 3262,
        "ZR": 3268, "ZB": 3271, "ZW": 3272, "ZS": 3376, "ZT": 3377, "KE": 3623, "GZ": 3886, "HOB": 3943, "RBB": 3963, "ARE": 4349}
W, BUF, NSUR, HZ = 252, 26, 200, (5, 20)
CAL = [s for s in CODE if s not in ("HOB", "RBB", "ARE")]
SPREADS = {f"{s} calendar": [(s, 1, False, "held"), (s, -1, False, "next")] for s in CAL}
SPREADS |= {f"{s} listed": [(s, 1, False, "held")] for s in ("GZ", "RBB", "HOB", "ARE")}
SPREADS |= {
    "Brent-WTI": [("BRN", 1, False, "held"), ("CL", -1, False, "held")],
    "gold/silver": [("GC", 1, True, "held"), ("SI", -1, True, "held")], "platinum/palladium": [("PL", 1, True, "held"), ("PA", -1, True, "held")],
    "gold/platinum": [("GC", 1, True, "held"), ("PL", -1, True, "held")],
    "soybean crush": [("ZM", 0.022, False, "held"), ("ZL", 0.11, False, "held"), ("ZS", -0.01, False, "held")],
    "corn/wheat": [("ZC", 1, True, "held"), ("ZW", -1, True, "held")], "Chicago/Kansas wheat": [("ZW", 1, True, "held"), ("KE", -1, True, "held")],
    "soybeans/corn": [("ZS", 1, True, "held"), ("ZC", -1, True, "held")], "oats/corn": [("ZO", 1, True, "held"), ("ZC", -1, True, "held")],
    "live/feeder cattle": [("LE", 1, True, "held"), ("GF", -1, True, "held")], "hogs/corn": [("HE", 1, True, "held"), ("ZC", -1, True, "held")],
    "2y/5y Treasury": [("ZT", 1, True, "held"), ("ZF", -1, True, "held")], "5y/10y Treasury": [("ZF", 1, True, "held"), ("ZN", -1, True, "held")],
    "10y/30y Treasury": [("ZN", 1, True, "held"), ("ZB", -1, True, "held")], "EUR/CHF": [("6E", 1, True, "held"), ("6S", -1, True, "held")],
    "S&P/Nasdaq": [("ES", 1, True, "held"), ("NQ", -1, True, "held")]}


@lru_cache(maxsize=None)
def leg(sym):
    """Settlement and volume matrices (dates x contracts, contracts in delivery order) and each contract's last trade date."""
    c = pd.read_parquet(RAW_DIR / "contracts.parquet"); c = c[(c.contrcode == CODE[sym]) & c.ltd.notna()].sort_values("ltd")
    gap = (c.lasttrddate - c.firstnoticedate).dt.days.median()                  # deadline: first notice; where missing, last trade minus the code's
    fnd = c.firstnoticedate.fillna(c.lasttrddate - pd.Timedelta(days=gap) if gap > 3 else c.ltd)   # median gap (v2 correction, DECISIONS 2026-10-25)
    c["ltd"] = pd.concat([c.ltd, fnd], axis=1).min(axis=1)
    p = pd.read_parquet(RAW_DIR / "prices" / f"{CODE[sym]}.parquet").dropna(subset=["settlement"]).drop_duplicates(["futcode", "date"])
    p = p[p.futcode.isin(c.futcode)]
    P = p.pivot(index="date", columns="futcode", values="settlement").reindex(columns=c.futcode).astype(float)
    V = p.pivot(index="date", columns="futcode", values="volume").reindex(index=P.index, columns=c.futcode).astype(float).fillna(0)
    return P, V, pd.DatetimeIndex(c.ltd.values)


class Spread:
    def __init__(self, legs, start, end, w=W, nxt="listed"):
        self.w = w
        mats = [leg(s) for s, *_ in legs]; D = mats[0][0].index
        for P, _, _ in mats[1:]:
            D = D.intersection(P.index)
        D = D.sort_values(); self.D, self.legs = D, legs; n = len(D)
        self.F, cols = [], []
        for (s, w, lg, role), (P, V, ltd) in zip(legs, mats):
            A = P.reindex(D).values; A = np.log(np.where(A > 0, A, np.nan)) if lg else A; Vv = V.reindex(D).fillna(0).values
            lpos = np.searchsorted(D, ltd, "right") - 1; obs = np.cumsum(~np.isnan(A), 0) - 1
            ok = (lpos[None, :] - np.arange(n)[:, None] >= BUF) & (obs >= w) & ~np.isnan(A) & (np.r_[np.zeros((1, A.shape[1])), Vv[:-1]] > 0)
            if role == "held":
                c = np.where(ok.any(1), ok.argmax(1), -1)
            else:                                                 # next listed contract after leg 0's; it too needs history and yesterday's volume
                c0 = cols[0]; c = np.where((c0 >= 0) & (c0 + 1 < A.shape[1]), c0 + 1, -1); cc = np.clip(c, 0, A.shape[1] - 1); r = np.arange(n)
                c = np.where((c >= 0) & ok[r, cc], c, -1)
                if nxt == "liquid":                                 # supplementary: the next contract that is itself eligible
                    later = ok & (np.arange(A.shape[1])[None, :] > c0[:, None]); c = np.where((c0 >= 0) & later.any(1), later.argmax(1), -1)
            self.F.append(A); cols.append(c)
        i = np.arange(n); good = np.all([c >= 0 for c in cols], 0) & (D >= start) & (D <= end) & (i >= w) & (i + 22 < n)
        self.i, self.cols, self.year = i[good], [c[good] for c in cols], D[good].year.values

    def stats(self, F=None):
        F = F or self.F; W = self.w; R = self.i[:, None] + np.arange(-W + 1, 23)
        X = sum(w * A[R, c[:, None]] for (s, w, lg, role), A, c in zip(self.legs, F, self.cols))
        win = X[:, :W]; ok = (np.isfinite(win).sum(1) >= 0.8 * W) & np.isfinite(X[:, [W - 1, W, W + 4, W + 20]]).all(1)
        X, win, yr = X[ok], win[ok], self.year[ok]
        tm, ts, tm63 = np.nanmean(win, 1), np.nanstd(win, 1), np.nanmean(win[:, -63:], 1)
        xt, x1 = X[:, W - 1], X[:, W]; y = {h: X[:, W + h] - x1 for h in HZ}; d1 = x1 - xt; dev = (xt - tm) / ts
        sl = lambda x, z: (lambda m: np.polyfit(x[m], z[m], 1)[0] if m.sum() > 30 else np.nan)(np.isfinite(x) & np.isfinite(z))
        out = {"n": int(ok.sum()), "b20": sl(dev, y[20] / ts), "b5": sl(dev, y[5] / ts), "b20_63": sl((xt - tm63) / ts, y[20] / ts),
               "VR20": np.mean(y[20] ** 2) / (20 * np.mean(d1 ** 2)), "VR5": np.mean(y[5] ** 2) / (5 * np.mean(d1 ** 2))}
        for yy in range(2006, 2018):
            m = yr == yy; out[f"y{yy}"] = sl(dev[m], (y[20] / ts)[m]); out[f"loyo{yy}"] = sl(dev[~m], (y[20] / ts)[~m]) if m.any() else np.nan
        for h, (a, b) in (("h1", (2010, 2013)), ("h2", (2014, 2017))):
            m = (yr >= a) & (yr <= b); out[h] = sl(dev[m], (y[20] / ts)[m])
        return out

    def flipped(self, rng):
        coin, out = rng.choice([-1.0, 1.0], len(self.D)), []
        for A in self.F:
            B = A.copy()
            for j in range(A.shape[1]):
                r = np.flatnonzero(~np.isnan(A[:, j]))
                if len(r) > 1:
                    v = A[r, j]; B[r, j] = v[0] + np.r_[0, np.cumsum(coin[r[1:]] * np.diff(v))]
            out.append(B)
        return out


def run(name, start, end, seed, w=W, nxt="listed"):
    try:
        s = Spread(SPREADS[name], start, end, w, nxt)
    except Exception as e:                                             # recorded, not hidden
        return dict(spread=name, error=repr(e)[:120])
    if len(s.i) < 200:
        return dict(spread=name, error=f"only {len(s.i)} eligible dates")
    d = s.stats(); rng = np.random.default_rng(seed); nul = pd.DataFrame([s.stats(s.flipped(rng)) for _ in range(NSUR)])
    r = dict(spread=name, **{k: d[k] for k in ("n", "b20", "b5", "b20_63", "VR20", "VR5", "h1", "h2")})
    for k in ("b20", "b5", "b20_63", "VR20", "VR5"):
        r[f"z_{k}"] = (d[k] - nul[k].mean()) / nul[k].std()
    ys = [d[f"y{y}"] for y in range(2010, 2018) if np.isfinite(d[f"y{y}"])]; lo = [d[f"loyo{y}"] for y in range(2010, 2018) if np.isfinite(d[f"loyo{y}"])]
    r |= dict(years_neg=int(np.sum(np.array(ys) < 0)), years=len(ys), loyo_max=max(lo) if lo else np.nan)
    sig = (r["z_b20"] <= -3.3 or r["z_VR20"] <= -3.3)
    r["PASS"] = bool(sig and r["h1"] < 0 and r["h2"] < 0 and r["years_neg"] >= 6 and r["loyo_max"] < 0)
    return r


if __name__ == "__main__":
    a = sys.argv[1:]; start, end = (a[0], a[1]) if len(a) >= 2 and a[0][:2] in ("19", "20") else ("2010-01-01", "2017-12-31")
    names = [x for x in a if x in SPREADS] or list(SPREADS); supp = "--supp" in a      # supplementary: liquid next contract, short windows
    SHORT = {"ES", "NQ", "ZT", "ZF", "ZN", "ZB"}
    opts = {nm: ((126 if any(l[0] in SHORT for l in SPREADS[nm]) else W), "liquid") if supp else (W, "listed") for nm in names}
    import futures_sweep as fs                                       # workers unpickle functions by module name, not __main__
    res = pd.DataFrame(Parallel(n_jobs=-1)(delayed(fs.run)(nm, start, end, 100 + k, *opts[nm]) for k, nm in enumerate(names)))
    out = REPO_ROOT / "results" / "20261025_sweep"; out.mkdir(parents=True, exist_ok=True); tag = f"{start[:4]}_{end[:4]}" + ("_supp" if supp else "")
    res.to_csv(out / f"futures_{tag}.csv", index=False)
    cols = ["spread", "n", "b20", "z_b20", "b5", "z_b5", "z_b20_63", "VR20", "z_VR20", "z_VR5", "h1", "h2", "years_neg", "loyo_max", "PASS", "error"]
    with pd.option_context("display.width", 250, "display.max_rows", 200):
        txt = res.reindex(columns=cols).sort_values("z_b20").round(3).to_string(index=False); print(txt)
    (out / f"futures_{tag}.txt").write_text(txt + "\n")
