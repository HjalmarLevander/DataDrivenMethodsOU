"""U1 of the pre-registered selective pairs book: S&P 500 same-industry stock pairs, CRSP, DEVELOPMENT 2001-2012 ONLY.

Survivorship-free: point-in-time S&P membership and GICS industry groups, delisting returns, CRSP closing quotes for costs.
Run from this folder:  PYTHONPATH=../../src caffeinate -i ../../.venv/bin/python run_crsp.py
Output: out/crsp_pairs.csv (one row per pair-period), out/crsp_daily.csv (book returns), out/crsp_trades.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from pairbook import FORM, K, TRADE, Z_IN, Z_STOP, ou_diagnostics, signals_z, ssd_top, trade_pair
from project.simtrade import Band, window_estimates

CUT = "2012-12-31"                      # equity protocol: nothing after the development period is loaded
RAW = Path("../../data/raw/equity")
EDA_PAIRS = {(11850, 14541), (11308, 13856), (92611, 91233), (48725, 62148), (66181, 61399), (86868, 69032), (47896, 59408)}
BAND = Band(1.0)


def load():
    d = pd.read_parquet(RAW / "daily.parquet")
    d = d[d.date <= CUT]
    d["prc"] = d.prc.abs()
    d["q"] = ((d.ask - d.bid) / ((d.ask + d.bid) / 2)).where((d.bid > 0) & (d.ask >= d.bid)).clip(upper=0.02)   # a bad quote cannot cost more than 2%
    R, P, Q = (d.pivot(index="date", columns="permno", values=v).astype(float) for v in ("ret", "prc", "q"))
    for M in (R, P, Q):
        M.index = pd.to_datetime(M.index)
    dl = pd.read_parquet(RAW / "delistings.parquet")
    dl = dl[dl.dlstdt <= CUT]
    for _, row in dl.iterrows():                                  # delisting return on the last trading day
        if row.permno not in R.columns:
            continue
        col = R[row.permno]
        last = col.last_valid_index()
        if last is None or last >= pd.Timestamp(CUT) - pd.Timedelta(days=5):
            continue
        dr = row.dlret if pd.notna(row.dlret) else (-0.30 if pd.notna(row.dlstcd) and 500 <= row.dlstcd < 600 else 0.0)
        R.loc[last, row.permno] = (1 + col[last]) * (1 + dr) - 1
    mem = pd.read_parquet(RAW / "sp500_members.parquet")
    gics = pd.read_parquet(RAW / "gics_history.parquet").dropna(subset=["permno"])
    gics["permno"] = gics.permno.astype(int)
    return R, P, Q, mem, gics


def point_in_time(mem, gics, day):
    day = str(day.date())
    m = mem[(mem.member_from <= day) & (mem.member_to.fillna("9999") >= day)].permno.astype(int).unique()
    g = gics[(gics.indfrom <= day) & (gics.indthru.fillna("9999") >= day) & (gics.linkdt.fillna("0000") <= day)
             & (gics.linkenddt.fillna("9999") >= day)].drop_duplicates("permno", keep="last").set_index("permno").ggroup
    return g.reindex(m).dropna()


def run_pair(key, s, rY, rX, beta, qY, qX, vix, F, seed):
    """MCMC diagnostics on the formation spread, then every variant on the trading window."""
    w, hl = ou_diagnostics(s[:F], seed)
    m, sd = signals_z(s, F)
    out = dict(key=key, w=w, hl=hl, beta=beta)
    variants = {"primary": dict(), "no news filter": dict(news=False), "hold 10": dict(hold=10), "VIX scaled": dict(vix_scale=True)}
    res = {name: trade_pair(s, rY, rX, beta, qY, qX, F, m, Z_IN * sd, Z_STOP * sd, vix=vix, **kw) for name, kw in variants.items()}
    c = np.nanmedian(qY) + abs(beta) * np.nanmedian(qX)                 # round trip in spread units, for Bertram's band
    rng = np.random.default_rng(seed)
    mu, sh, _ = window_estimates(np.nan_to_num(s, nan=s[np.isfinite(s)][-1]), FORM, F, rng)
    res["Bertram band"] = trade_pair(s, rY, rX, beta, qY, qX, F, mu, sh * np.interp(c / sh, BAND.r, BAND.g), Z_STOP * sh, vix=vix)
    return out, res


def main():
    R, P, Q, mem, gics = load()
    vix = pd.read_csv("../eda_etf_pairs/data/close.csv", index_col=0, parse_dates=True)["^VIX"].reindex(R.index).ffill().values
    dates = R.index
    starts = [np.searchsorted(dates, pd.Timestamp(f"{y}-{m:02d}-01")) for y in range(2003, 2013) for m in (1, 7)]
    jobs, meta = [], []
    for p, f in enumerate(starts):
        g = point_in_time(mem, gics, dates[f - 1])
        win = R.iloc[f - FORM:f]
        ok = [c for c in g.index if c in R.columns and win[c].notna().all() and P.iloc[f - 1].get(c, 0) >= 5]
        idx = (1 + win[ok]).cumprod().values
        idx = idx / idx[0]
        pos = {c: k for k, c in enumerate(ok)}
        excl = {(pos[a], pos[b]) for a, b in EDA_PAIRS if a in pos and b in pos}      # the EDA's own stock pairs stay out
        pairs = ssd_top(idx, g.reindex(ok).values, K, exclude=excl)
        end = min(f + TRADE, len(dates))
        for i, j in pairs:
            a, b = ok[i], ok[j]
            seg = R[[a, b]].iloc[f - FORM:end]
            li = np.log((1 + seg.fillna(np.nan)).cumprod())              # NaN after a delisting stays NaN
            beta = np.polyfit(li[b].values[:FORM], li[a].values[:FORM], 1)[0]
            s = (li[a] - beta * li[b]).ffill().values                          # a missing day carries the last spread
            tr = slice(f, end)
            qa = Q[a].iloc[tr].fillna(Q[a].iloc[f - 20:end].rolling(20, min_periods=1).median().iloc[20:]).fillna(0.001).values
            qb = Q[b].iloc[tr].fillna(Q[b].iloc[f - 20:end].rolling(20, min_periods=1).median().iloc[20:]).fillna(0.001).values
            jobs.append((f"{p}:{a}/{b}", s, R[a].iloc[tr].values, R[b].iloc[tr].values, beta, qa, qb, vix[tr], FORM, 1000 * p + len(meta)))
            meta.append(dict(key=f"{p}:{a}/{b}", period=p, start=dates[f].date(), Y=a, X=b, group=g[a]))
        print(f"formation {p + 1}/{len(starts)} {dates[f].date()}: {len(ok)} eligible stocks, {len(pairs)} pairs", flush=True)
    res = Parallel(n_jobs=8)(delayed(run_pair)(*j) for j in jobs)
    M = pd.DataFrame(meta).merge(pd.DataFrame([r[0] for r in res]), on="key")
    M["book"] = np.where(M.w <= M.groupby("period").w.transform("median"), "LOW-W", "HIGH-W")
    Path("out").mkdir(exist_ok=True)
    M.to_csv("out/crsp_pairs.csv", index=False)
    daily, trades = [], []
    book_of = M.set_index("key").book
    for meta_row, (_, r) in zip(meta, res):
        f = starts[meta_row["period"]]
        idx = dates[f:min(f + TRADE, len(dates))]
        book = book_of[meta_row["key"]]
        for v, (net, gross, tr) in r.items():
            daily.append(pd.DataFrame(dict(date=idx, key=meta_row["key"], period=meta_row["period"], book=book, variant=v, net=net, gross=gross)))
            trades += [dict(key=meta_row["key"], book=book, variant=v, **t) for t in tr]
    D = pd.concat(daily)
    D.to_csv("out/crsp_pair_daily.csv.gz", index=False)
    pd.DataFrame(trades).to_csv("out/crsp_trades.csv", index=False)
    print("done:", len(M), "pair-periods")


if __name__ == "__main__":
    main()
