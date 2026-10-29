"""Hindsight-ceiling screen of more spreads, 2010-2017 only (pre-registered, DECISIONS 2026-10-24).

For each spread (one delivery month held fixed): how big are 20-session moves next to costs, and how much of them would even a HINDSIGHT
centre explain? A hindsight centre contains the contract's future, which is built on X[t+21], so a martingale also shows R^2 > 0; the null
(daily increments sign-flipped, one coin per date, levels rebuilt, centres recomputed) carries the same leak, so only the EXCESS counts.
Usage: python ceiling_screen.py         outputs results/20261024_ceiling_screen/{screen.csv, report.txt}
"""
import numpy as np
import pandas as pd
import spread_data as sd

from ouspread.data.pull import REPO_ROOT

H, W, NSUR, BUF, C = 20, 252, 200, 26, 0.05
sd.SPREADS.update({
    "gasoline - distillate": [("RB", 42.0, 0), ("HO", -42.0, 0)],
    "CL M-M6": [("CL", 1.0, 0), ("CL", -1.0, 6)],
    "RB M-M1": [("RB", 42.0, 0), ("RB", -42.0, 1)], "RB M-M6": [("RB", 42.0, 0), ("RB", -42.0, 6)],
    "HO M-M1": [("HO", 42.0, 0), ("HO", -42.0, 1)], "HO M-M6": [("HO", 42.0, 0), ("HO", -42.0, 6)]})
NAMES = ["gasoline crack", "distillate crack", "3-2-1 crack", "gasoline - distillate", "CL calendar", "CL M-M6",
         "RB M-M1", "RB M-M6", "HO M-M1", "HO M-M6", "Brent-WTI"]                  # "CL calendar" = CL M-M1
rng = np.random.default_rng(24)


class Panel:
    def __init__(self, name, start="2010-01-01", end="2017-12-31", h=H):
        self.h = h
        P, B, V = sd.spread(name); A = P.values; self.A0, ncol = A, A.shape[1]
        self.rows = [np.flatnonzero(~np.isnan(A[:, j])) for j in range(ncol)]
        obs = np.cumsum(~np.isnan(A), 0) - 1
        E = (B.values >= BUF) & V.values & (obs >= W) & ~np.isnan(A)
        d = np.flatnonzero(E.any(1) & (P.index >= start) & (P.index <= end)); j = E[d].argmax(1)
        i = np.array([np.searchsorted(self.rows[jj], dd) for dd, jj in zip(d, j)]); ok = i + h + 1 < np.array([len(self.rows[jj]) for jj in j])
        self.j, self.i, self.year = j[ok], i[ok], P.index[d[ok]].year.values

    def stats(self, A):
        H = self.h; X, y, d1, cA, cB, tm, ts = (np.empty(len(self.j)) for _ in range(7))
        for jj in np.unique(self.j):
            q = self.j == jj; i = self.i[q]; v = A[self.rows[jj], jj]; cs = np.r_[0, np.cumsum(v)]; c2 = np.r_[0, np.cumsum(v * v)]; n = len(v)
            X[q], y[q], d1[q] = v[i], v[i + H + 1] - v[i + 1], v[i + 1] - v[i]
            cA[q], cB[q] = cs[-1] / n, (cs[-1] - (cs[i + H + 2] - cs[i + 1])) / (n - H - 1)
            tm[q] = (cs[i + 1] - cs[i + 1 - W]) / W; ts[q] = np.sqrt(np.maximum((c2[i + 1] - c2[i + 1 - W]) / W - tm[q] ** 2, 1e-12))
        r2 = lambda x, z: np.corrcoef(x, z)[0, 1] ** 2
        out = {"R2_B": r2(cB - X, y), "R2_A": r2(cA - X, y), "VR": np.mean(y * y) / (H * np.mean(d1 * d1)),
               "b_trail": np.polyfit((X - tm) / ts, y / ts, 1)[0], "move": np.median(np.abs(y))}
        for half, yrs in (("h1", (2010, 2013)), ("h2", (2014, 2017))):
            m = (self.year >= yrs[0]) & (self.year <= yrs[1]); out[f"R2_B_{half}"] = r2((cB - X)[m], y[m]) if m.sum() > 2 else np.nan
        for yr in np.unique(self.year):
            m = self.year == yr; out[f"b_{yr}"] = np.polyfit(((X - tm) / ts)[m], (y / ts)[m], 1)[0]
        return out

    def flipped(self):
        coin, A = rng.choice([-1.0, 1.0], self.A0.shape[0]), self.A0.copy()
        for j, r in enumerate(self.rows):
            if len(r) > 1:
                v = self.A0[r, j]; A[r, j] = v[0] + np.r_[0, np.cumsum(coin[r[1:]] * np.diff(v))]
        return A

    def ou(self, hl):
        p, A = np.exp(-np.log(2) / hl), self.A0.copy()
        for j, r in enumerate(self.rows):
            if len(r) > 2:
                v = self.A0[r, j]; s = np.std(np.diff(v)) / np.sqrt(2 * (1 - p)); e = rng.normal(0, s * np.sqrt(1 - p * p), len(r)); x = np.empty(len(r))
                x[0] = rng.normal(0, s)
                for t in range(1, len(r)):
                    x[t] = p * x[t - 1] + e[t]
                A[r, j] = v.mean() + x
        return A


if __name__ == "__main__":
    rows, L = [], []
    say = lambda s: (print(s), L.append(s))
    say(f"Screen, 2010-17, held contract (>= {BUF} sessions left, >= {W} prior settlements), h = {H}, c = ${C}/bbl. z against {NSUR} sign-flip surrogates.")
    say(f"{'spread':24s} {'days':>5s} {'move/c':>7s} | {'R2_B':>6s} {'null':>6s} {'excess':>7s} {'z':>5s} {'h1 ex':>6s} {'h2 ex':>6s} | {'R2_A ex':>7s} | "
        f"{'VR20':>5s} {'z':>5s} | {'b_trail':>7s} {'z':>5s} | {'OU60 exB':>8s} {'OU120 exB':>9s} | verdict")
    for nm in NAMES:
        p = Panel(nm); d = p.stats(p.A0); nul = pd.DataFrame([p.stats(p.flipped()) for _ in range(NSUR)]); o60, o120 = p.stats(p.ou(60)), p.stats(p.ou(120))
        z = lambda k: (d[k] - nul[k].mean()) / nul[k].std(); ex = lambda k, v=None: (d if v is None else v)[k] - nul[k].mean()
        passed = ex("R2_B") >= 0.05 and z("R2_B") >= 3 and ex("R2_B_h1") >= 0.025 and ex("R2_B_h2") >= 0.025 and d["move"] >= 10 * C
        r = dict(spread=nm, days=len(p.j), move_over_c=d["move"] / C, move_over_c02=d["move"] / 0.02, R2_B=d["R2_B"], null_R2_B=nul.R2_B.mean(), excess_B=ex("R2_B"),
                 z_B=z("R2_B"), ex_h1=ex("R2_B_h1"), ex_h2=ex("R2_B_h2"), excess_A=ex("R2_A"), VR=d["VR"], z_VR=z("VR"), b_trail=d["b_trail"], z_trail=z("b_trail"),
                 ou60_excess_B=ex("R2_B", o60), ou120_excess_B=ex("R2_B", o120), ou60_VR=o60["VR"], ou120_VR=o120["VR"], meaningful=passed)
        rows.append(r)
        say(f"{nm:24s} {r['days']:5d} {r['move_over_c']:7.0f} | {r['R2_B']:6.3f} {r['null_R2_B']:6.3f} {r['excess_B']:+7.3f} {r['z_B']:+5.1f} {r['ex_h1']:+6.3f} {r['ex_h2']:+6.3f} | "
            f"{r['excess_A']:+7.3f} | {r['VR']:5.2f} {r['z_VR']:+5.1f} | {r['b_trail']:+7.3f} {r['z_trail']:+5.1f} | {r['ou60_excess_B']:+8.3f} {r['ou120_excess_B']:+9.3f} | "
            f"{'MEANINGFUL' if passed else 'no'}")
    out = REPO_ROOT / "results" / "20261024_ceiling_screen"; out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "screen.csv", index=False); (out / "report.txt").write_text("\n".join(L) + "\n")
