"""The pre-registered signal screen (DECISIONS 2026-10-21). Development years 2010-2017; gasoline and distillate cracks.

For every signal date (held contract, as reversion.py) and horizon h: Y = within-contract change from t+1 to t+1+h over the
window sd, X = the signal, b = OLS slope. Null: sign-flipped daily increments (shared coin per date); price-derived signals
are recomputed on each surrogate, the EIA signals are held fixed. Output: one row per (spread, signal, h) with b, null
mean/sd, z, and the slopes in each half (2010-13, 2014-17) for the sign-consistency rule.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pywt
from reversion import W, Setup, roll_stats, slope
from spread_data import spread

NSUR, HZ = 300, (1, 5, 10, 20)
EIA = Path(__file__).resolve().parents[2] / "data" / "raw" / "eia"
STOCKS = {"gasoline crack": "WGTSTUS1", "distillate crack": "WDISTUS1"}
rng = np.random.default_rng(21)


def eia(code):
    """Seasonal deviation and surprise, usable from the Thursday after the week-ending Friday; scaled by a trailing 156-week sd."""
    x = pd.read_excel(EIA / f"{code}.xls", sheet_name="Data 1", skiprows=2); x.columns = ["week", "v"]
    x = x.set_index("week").v.astype(float); wk = x.index.isocalendar().week.values
    dv, ch = x.copy() * np.nan, x.diff()
    sv = ch.copy() * np.nan
    for i, t in enumerate(x.index):
        past = x[(x.index < t) & (x.index >= t - pd.DateOffset(years=5, days=3))]
        same = past[np.abs(past.index.isocalendar().week.values - wk[i]) == 0]
        if len(same) >= 4:
            dv.iloc[i] = x.iloc[i] - same.mean()
            sv.iloc[i] = ch.iloc[i] - ch.reindex(same.index).mean()
    sc = lambda s: s / s.rolling(156, min_periods=104).std()
    out = pd.DataFrame({"level": sc(dv), "surprise": sc(sv)})
    out.index = out.index + pd.Timedelta(days=6)                               # Thursday after the week-ending Friday
    return out


def wavelet_last(w):
    c = pywt.wavedec(w, "db4", level=4, mode="symmetric")
    lam = np.median(np.abs(c[-1])) / 0.6745 * np.sqrt(2 * np.log(len(w)))
    c = [c[0]] + [pywt.threshold(d, lam, "soft") for d in c[1:]]
    return pywt.waverec(c, "db4", mode="symmetric")[len(w) - 1]


class Screen:
    def __init__(self, name):
        self.st = st = Setup(name, 30, HZ); P = spread(name)[0]; cols = list(P.columns); col = {M: k for k, M in enumerate(cols)}
        self.dates = P.index[st.rt]; M = [cols[j] for j in st.j]
        self.c1 = np.array([col.get(m + 1, -1) for m in M]); self.c12 = np.array([col.get(m + 12, -1) for m in M])
        e = eia(STOCKS[name])
        al = e.reindex(e.index.union(self.dates)).ffill().reindex(self.dates)  # last report available on or before t
        self.inv, self.surp = al.level.values, al.surprise.values
        self.half = np.where(st.year <= 2013, 0, 1)

    def signals(self, A):
        st = self.st; n = st.n; mu, sd, wl, vr = (np.empty(n) for _ in range(4))
        for j in np.unique(st.j):
            q = np.flatnonzero(st.j == j); L = A[st.rows[j], j]; m, s, _ = roll_stats(L)
            for k in q:
                i = st.i[k]; mu[k], sd[k] = m[i], s[i]
                wl[k] = wavelet_last(L[i - W + 1:i + 1])
                vr[k] = np.std(np.diff(L[i - 20:i + 1])) / np.std(np.diff(L[i - W:i]))
        Lt = A[st.rt, st.j]; get = lambda c: np.where(c >= 0, A[st.rt, np.maximum(c, 0)], np.nan)
        X = {"raw deviation": (Lt - mu) / sd, "S1 wavelet": (wl - mu) / sd, "S2 near carry": (Lt - get(self.c1)) / sd,
             "S3 far curve": (Lt - get(self.c12)) / sd, "S4 inventory": self.inv, "S5 inv surprise": self.surp}
        Y = {h: (A[st.rth[h], st.j] - A[st.rt1, st.j]) / sd for h in HZ}
        return X, Y, vr

    def stats(self, A):
        X, Y, vr = self.signals(A); out = {}
        lo, hi = np.nanquantile(vr, [1 / 3, 2 / 3])
        for h in HZ:
            for nm, x in X.items():
                ok = np.isfinite(x) & np.isfinite(Y[h])
                out[nm, h] = slope(x[ok], Y[h][ok])
                for hv in (0, 1):
                    o = ok & (self.half == hv); out[nm, h, hv] = slope(x[o], Y[h][o])
            x0 = X["raw deviation"]; t, b = vr >= hi, vr <= lo
            out["S6 vol regime", h] = slope(x0[t], Y[h][t]) - slope(x0[b], Y[h][b])
            for hv in (0, 1):
                tt, bb = t & (self.half == hv), b & (self.half == hv)
                out["S6 vol regime", h, hv] = slope(x0[tt], Y[h][tt]) - slope(x0[bb], Y[h][bb])
        return out


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "."); rows = []
    for name in STOCKS:
        sc = Screen(name); d = sc.stats(sc.st.A0); X0 = sc.signals(sc.st.A0)[0]
        nul = [sc.stats(sc.st.flipped(rng.choice([-1.0, 1.0], sc.st.A0.shape[0]))) for _ in range(NSUR)]
        for key in [k for k in d if len(k) == 2]:
            nv = np.array([x[key] for x in nul])
            rows.append(dict(spread=name, signal=key[0], h=key[1], b=d[key], null_mean=nv.mean(), null_sd=nv.std(),
                             z=(d[key] - nv.mean()) / nv.std(), b_2010_13=d[key + (0,)], b_2014_17=d[key + (1,)],
                             n=int(np.isfinite(X0.get(key[0], X0["raw deviation"])).sum())))
        print(f"{name} done", flush=True)
    df = pd.DataFrame(rows); df.to_csv(out / "signal_screen.csv", index=False)
    pd.set_option("display.width", 200)
    print(df.pivot_table(index=["signal", "h"], columns="spread", values="z").round(2).to_string())
