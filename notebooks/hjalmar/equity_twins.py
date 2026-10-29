"""Spreads of SPOT prices that are claims on the same cash flows (pre-registered, DECISIONS 2026-10-25, parts B1 and B2). Equity development 2001-2012.

B1 twin share classes, found without names: permno pairs with daily-return correlation >= 0.95 over >= 500 common days.
B2 SPY against its sector-SPDR basket (weights: trailing 252-day sum-to-one regression, refit monthly, applied out of sample).
Spread = difference of cumulative log total returns. Same statistics and sign-flip null as the futures sweep; cost = quoted spreads.
Usage: python equity_twins.py [daily parquet files...]     default: the S&P-member pull; after the twins pull, e.g.
       python equity_twins.py ../../data/raw/twins/twin_daily.parquet ../../data/raw/twins/etf_twins_daily.parquet
"""
import sys

import numpy as np
import pandas as pd

from ouspread.data.pull import RAW_DIR, REPO_ROOT

DEV, W, NSUR = ("2001-01-01", "2012-12-31"), 252, 200
OUT = REPO_ROOT / "results" / "20261025_sweep"; L = []
say = lambda s: (print(s), L.append(s))
rng = np.random.default_rng(25)

FILES = sys.argv[1:] or [RAW_DIR / "equity" / "daily.parquet"]; TAG = "" if len(sys.argv) == 1 else "_pull"
d = pd.concat([pd.read_parquet(f, columns=["permno", "date", "ret", "prc", "bid", "ask"]) for f in FILES]).drop_duplicates(["permno", "date"])
d["date"] = pd.to_datetime(d.date); d = d[(d.date >= "2000-01-01") & (d.date <= DEV[1])]
R = d.pivot(index="date", columns="permno", values="ret").astype(float)
mid = ((d.bid + d.ask) / 2).where((d.bid > 0) & (d.ask > d.bid)); d["qs"] = (d.ask - d.bid) / mid
QS = d.pivot(index="date", columns="permno", values="qs").astype(float)


def stats(x):
    """x: log spread (1-D, no gaps). Slopes at h = 1, 5, 20 on the deviation from the trailing 252 mean (sd units), VR(5), VR(20)."""
    n = len(x); i = np.arange(W, n - 21); win = np.lib.stride_tricks.sliding_window_view(x, W)[i - W + 1]
    tm, ts = win.mean(1), win.std(1); dev = (x[i] - tm) / ts; d1 = x[i + 1] - x[i]; out = {"ts": np.median(ts)}
    for h in (1, 5, 20):
        y = x[i + 1 + h] - x[i + 1]; out[f"b{h}"] = np.polyfit(dev, y / ts, 1)[0]
        if h > 1:
            out[f"VR{h}"] = np.mean(y ** 2) / (h * np.mean(d1 ** 2))
    return out


def test(name, x, cost):
    s = stats(x); dx = np.diff(x); nul = pd.DataFrame([stats(np.r_[x[0], x[0] + np.cumsum(dx * rng.choice([-1.0, 1.0], len(dx)))]) for _ in range(NSUR)])
    z = {k: (s[k] - nul[k].mean()) / nul[k].std() for k in ("b1", "b5", "b20", "VR5", "VR20")}
    gross = -s["b5"] * s["ts"]                                    # expected 5-session give-back of a 1-sd deviation, log units
    ok = z["b5"] <= -3 and gross > cost
    say(f"{name:34s} n {len(x):5d} sd {s['ts'] * 1e4:6.1f}bp | b1 {s['b1']:+.3f} ({z['b1']:+.1f}) b5 {s['b5']:+.3f} ({z['b5']:+.1f}) b20 {s['b20']:+.3f} ({z['b20']:+.1f}) | "
        f"VR5 {s['VR5']:.2f} ({z['VR5']:+.1f}) VR20 {s['VR20']:.2f} ({z['VR20']:+.1f}) | 5-day give-back of 1 sd {gross * 1e4:+6.1f}bp vs cost {cost * 1e4:5.1f}bp | "
        f"{'TRADABLE-REVERTING' if ok else 'no'}")
    return dict(name=name, n=len(x), sd_bp=s["ts"] * 1e4, cost_bp=cost * 1e4, gross5_bp=gross * 1e4, **{k: s[k] for k in ("b1", "b5", "b20", "VR5", "VR20")},
                **{f"z_{k}": v for k, v in z.items()}, tradable=ok)


rows = []
# ---- B1: twins
Rd = R[(R.index >= DEV[0])]; M = Rd.notna().values.astype(float); Z = np.nan_to_num(Rd.values)
n = M.T @ M; sx = Z.T @ M; sxx = (Z * Z).T @ M; sxy = Z.T @ Z
with np.errstate(invalid="ignore", divide="ignore"):
    C = (n * sxy - sx * sx.T) / np.sqrt((n * sxx - sx ** 2) * (n * sxx.T - sx.T ** 2))
iu = np.triu_indices_from(C, 1); hit = (C[iu] >= 0.95) & (n[iu] >= 500)
pairs = [(Rd.columns[a], Rd.columns[b], C[a, b], int(n[a, b])) for a, b in zip(iu[0][hit], iu[1][hit])]
say(f"B1 twins, {DEV[0][:4]}-{DEV[1][:4]}: {len(pairs)} permno pairs with return correlation >= 0.95 over >= 500 common days")
for a, b, c, nn in pairs:
    both = Rd[[a, b]].dropna(); x = np.cumsum(np.log1p(both[a].values)) - np.cumsum(np.log1p(both[b].values))
    cost = float((QS.loc[both.index, a] + QS.loc[both.index, b]).median())
    say(f"  pair {a}/{b}: corr {c:.3f}, {nn} days, {both.index[0].date()}..{both.index[-1].date()}, last prices "
        f"{d[(d.permno == a)].prc.abs().iloc[-1]:.2f} / {d[(d.permno == b)].prc.abs().iloc[-1]:.2f}")
    if len(x) > W + 60:
        rows.append(test(f"twin {a}/{b}", x, cost) | dict(kind="twin", a=a, b=b))

# ---- B2: SPY against the sector basket (only with the S&P-member pull, which holds the sector SPDRs)
def spy_basket():
    etf = pd.read_parquet(RAW_DIR / "equity" / "sector_etfs.parquet").drop_duplicates("permno"); tk = dict(zip(etf.permno, etf.ticker))
    spy = [p for p, t in tk.items() if t == "SPY"][0]; sec = [p for p, t in tk.items() if t in ("XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY")]
    E = R[[spy] + sec].dropna(); months = E.index.to_period("M"); wts = pd.DataFrame(index=E.index, columns=sec, dtype=float)
    for m in months.unique():
        past = E[months < m].iloc[-W:]
        if len(past) < W:
            continue
        A, y = past[sec].values, past[spy].values; k = len(sec)                     # min |y - A w|^2 s.t. sum w = 1 (KKT system)
        K = np.block([[2 * A.T @ A, np.ones((k, 1))], [np.ones((1, k)), np.zeros((1, 1))]]); w = np.linalg.solve(K, np.r_[2 * A.T @ y, 1.0])[:k]
        wts.loc[months == m] = w
    E = E[wts.notna().all(1) & (E.index >= DEV[0])]; wts = wts.loc[E.index]
    basket = (E[sec].values * wts.values).sum(1); x = np.cumsum(np.log1p(E[spy].values)) - np.cumsum(np.log1p(basket))
    cost = float((QS.loc[E.index, spy] + (QS.loc[E.index, sec].values * wts.abs().values).sum(1)).median())
    say(f"\nB2 SPY vs sector basket: {len(x)} days {E.index[0].date()}..{E.index[-1].date()}; mean |weight| sum {wts.abs().sum(1).mean():.2f}")
    return test("SPY - sector basket", x, cost) | dict(kind="etf_basket")


if not TAG:
    rows.append(spy_basket())
OUT.mkdir(parents=True, exist_ok=True); pd.DataFrame(rows).to_csv(OUT / f"equity_twins{TAG}.csv", index=False); (OUT / f"equity_twins{TAG}.txt").write_text("\n".join(L) + "\n")
