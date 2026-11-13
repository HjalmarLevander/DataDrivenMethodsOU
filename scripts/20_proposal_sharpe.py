"""Stage 20: the BOOK Sharpe of the proposal's policies on stock pairs.

Stage 18 reported net P&L per pair-period and a cross-sectional t across pairs. That is not a Sharpe. This re-runs the same
policies keeping the DAILY P&L, builds an equal-capital book across the pairs live on each date, and annualises properly.
Development data 2003-2012 only. Output: results/extension/tables/proposal_sharpe.csv, proposal_daily.csv.gz
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/selective_pairs"))
import run_crsp

run_crsp.RAW = ROOT / "data/raw/equity"
from project import paths
from project.features import posterior_gate
from project.models import m_star, ou_mle
from project.online import GridOU
from project.simtrade import trade

WIN, REFIT, HOLD, STOP, NDRAW = 252, 5, 20, 4.0, 400
COSTS_BP = (2, 5, 10)
CELLS = [(0.90, 0.25), (0.95, 0.25)]
HL = np.geomspace(1, 2000, 50)
NAMES = ["z = 2", "MLE plug-in", "posterior plug-in"] + [f"filter {p:.2f}/{u:.2f}" for p, u in CELLS]


def one(key, s, beta, mu_dev, s_dev, seed):
    rng = np.random.default_rng(seed)
    T = len(s)
    sig = np.geomspace(0.02, 8.0, 50) * s_dev
    lp = lambda k, sg: -0.5 * (np.log(sg / np.sqrt(2 * k) / s_dev) / 1.5) ** 2
    anchors = {}
    for a in range(WIN, T, REFIT):
        w = s[a - WIN + 1:a + 1]
        if not np.isfinite(w).all():
            continue
        g = GridOU(1, HL, sig, lp, m0=mu_dev, tau=5 * s_dev)
        for i in range(len(w) - 1):
            g.add(w[i:i + 1], w[i + 1:i + 2])
        kd, sd_, md = g.draws(NDRAW, rng)[0]
        _, s_mle, mu_mle = ou_mle(w)
        anchors[a] = (w.mean(), w.std(), s_mle, mu_mle, sd_, md)
    daily = {}
    for bp in COSTS_BP:
        c = bp * 1e-4
        store = {n: dict(mu=np.full(T, np.nan), h=np.full(T, np.nan), s=np.full(T, np.nan),
                         gl=np.zeros(T, bool), gs=np.zeros(T, bool)) for n in NAMES}
        for a, (wm, ws, s_mle, mu_mle, sd_, md) in anchors.items():
            nxt = min(a + REFIT, T)
            sl = slice(a, nxt)
            b_mle = float(m_star(s_mle, c))
            store["z = 2"]["mu"][sl], store["z = 2"]["h"][sl], store["z = 2"]["s"][sl] = wm, 2 * ws, ws
            store["MLE plug-in"]["mu"][sl], store["MLE plug-in"]["h"][sl], store["MLE plug-in"]["s"][sl] = mu_mle, b_mle, s_mle
            pp = store["posterior plug-in"]
            pp["mu"][sl], pp["h"][sl], pp["s"][sl] = np.median(md), float(m_star(np.median(sd_), c)), np.median(sd_)
            for p0, u0 in CELLS:
                d = store[f"filter {p0:.2f}/{u0:.2f}"]
                d["mu"][sl], d["h"][sl], d["s"][sl] = mu_mle, b_mle, s_mle
                for t in range(a, nxt):
                    d["gl"][t] = posterior_gate(s[t], md, sd_, c, +1, p0, u0)
                    d["gs"][t] = posterior_gate(s[t], md, sd_, c, -1, p0, u0)
        for n in NAMES:
            d = store[n]
            ok = np.isfinite(d["mu"]) & np.isfinite(d["h"])
            gl = (d["gl"] & ok) if n.startswith("filter") else ok
            gs = (d["gs"] & ok) if n.startswith("filter") else ok
            pnl = trade(s, np.nan_to_num(d["mu"]), np.nan_to_num(d["h"], nan=1e9), np.nan_to_num(d["s"], nan=1.0),
                        gl, gs, c, WIN, cap=HOLD, stop_k=STOP, delay=1)[0]
            daily[f"{n}|{bp}"] = pnl[WIN:] / (1 + beta)
    return key, daily


def main():
    R, P, Q, mem, gics = run_crsp.load()
    M = pd.read_csv(ROOT / "experiments/wide_stock_screen/out/pairs.csv").sample(n=1500, random_state=1)
    dates = R.index
    starts = [np.searchsorted(dates, pd.Timestamp(f"{y}-{m:02d}-01")) for y in range(2003, 2013) for m in (1, 7)]
    jobs, idx = [], []
    for _, row in M.iterrows():
        f = starts[row.period]
        end = min(f + 126, len(dates))
        a, b = int(row.Y), int(row.X)
        seg = R[[a, b]].iloc[f - WIN:end]
        if seg.iloc[:WIN].isna().any().any():
            continue
        li = np.log((1 + seg).cumprod())
        s = (li[a] - row.beta * li[b]).ffill().values
        jobs.append((row.key, s, row.beta, s[:WIN].mean(), s[:WIN].std(), 7000 + len(jobs)))
        idx.append(dates[f:end])
    print(f"{len(jobs)} pair-periods", flush=True)
    res = Parallel(n_jobs=8, verbose=1)(delayed(one)(*j) for j in jobs)
    sh = lambda r: r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else np.nan
    rows, books = [], {}
    for n in NAMES:
        for bp in COSTS_BP:
            frames = [pd.Series(d[f"{n}|{bp}"], index=ix) for (_, d), ix in zip(res, idx)]
            book = pd.concat(frames).groupby(level=0).mean().sort_index()
            books[f"{n}|{bp}"] = book
            yrs = len(book) / 252
            eq = np.cumsum(book.values)
            y = book.groupby(book.index.year).sum()
            rows.append(dict(policy=n, cost_bp=bp, sharpe=sh(book), ret_pct=100 * book.mean() * 252,
                             vol_pct=100 * book.std() * np.sqrt(252), t=sh(book) * np.sqrt(yrs),
                             max_dd_pct=100 * float((np.maximum.accumulate(np.r_[0, eq]) - np.r_[0, eq]).max()),
                             positive_years=int((y > 0).sum()), years=len(y)))
    T2 = pd.DataFrame(rows)
    T2.round(3).to_csv(paths.EXT_T / "proposal_sharpe.csv", index=False)
    pd.DataFrame(books).to_csv(paths.EXT_T / "proposal_daily.csv.gz")
    pd.set_option("display.width", 220)
    print("\nBOOK-level results, equal capital per pair, development 2003-2012\n")
    print(T2.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
