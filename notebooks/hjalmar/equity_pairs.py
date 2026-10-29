"""Peer-stock pairs, Gatev-style, equity development 2001-2012 (pre-registered, DECISIONS 2026-10-25).
Usage: python equity_pairs.py"""
import numpy as np
import pandas as pd

from ouspread.data.pull import RAW_DIR, REPO_ROOT

NP, NSUR, rng, L = 20, 200, np.random.default_rng(31), []
say = lambda s: (print(s), L.append(s))
d = pd.read_parquet(RAW_DIR / "equity" / "daily.parquet", columns=["permno", "date", "ret", "bid", "ask"]); d["date"] = pd.to_datetime(d.date)
d = d[(d.date >= "2000-06-01") & (d.date <= "2012-12-31")]
mid = ((d.bid + d.ask) / 2).where((d.bid > 0) & (d.ask > d.bid)); d["qs"] = ((d.ask - d.bid) / mid).clip(upper=0.05)
R = d.pivot(index="date", columns="permno", values="ret").astype(float); QS = d.pivot(index="date", columns="permno", values="qs").astype(float).reindex_like(R)
mem = pd.read_parquet(RAW_DIR / "equity" / "sp500_members.parquet"); gic = pd.read_parquet(RAW_DIR / "equity" / "gics_history.parquet").dropna(subset=["permno"])
for c in ("member_from", "member_to"):
    mem[c] = pd.to_datetime(mem[c])
gic["indfrom"], gic["indthru"] = pd.to_datetime(gic.indfrom), pd.to_datetime(gic.indthru).fillna(pd.Timestamp("2100-01-01"))
D = R.index; obs, trades = [], []
for p in pd.date_range("2002-01-01", "2012-07-01", freq="6MS"):
    t0 = D.searchsorted(p); F, T = D[t0 - 252:t0], D[t0:t0 + 126]
    live = mem[(mem.member_from <= F[-1]) & (mem.member_to >= F[-1])].permno.unique()
    g = gic[(gic.indfrom <= F[-1]) & (gic.indthru >= F[-1])].drop_duplicates("permno").set_index("permno").ggroup
    cand = [x for x in live if x in R.columns and x in g.index and R.loc[F, x].notna().all()]
    I = np.log1p(R.loc[F, cand]).cumsum(); idx = np.exp(I.values)
    best = []
    for grp in g[cand].unique():
        k = [j for j, x in enumerate(cand) if g[x] == grp]
        for a in range(len(k)):
            for b in range(a + 1, len(k)):
                best.append((np.sum((idx[:, k[a]] - idx[:, k[b]]) ** 2), cand[k[a]], cand[k[b]]))
    for _, A, B in sorted(best)[:NP]:
        sF = I[A].values - I[B].values; m, sd = sF.mean(), sF.std()
        rt = R.loc[T, [A, B]]; n_ok = int(rt.notna().all(1).cumprod().sum())             # trade until either stock's returns stop
        if n_ok < 25:
            continue
        inc = (np.log1p(rt[A].values) - np.log1p(rt[B].values))[:n_ok]; q = QS.loc[T[:n_ok], [A, B]].sum(1).fillna(0.004).values
        obs.append(dict(period=p, T=T[:n_ok], s0=sF[-1], m=m, sd=sd, inc=inc, qs=q))


def slope(coins=None):
    X, Y = [], []
    for o in obs:
        c = 1.0 if coins is None else coins[o["T"]].values; s = o["s0"] + np.cumsum(o["inc"] * c)
        dev = (s - o["m"]) / o["sd"]; i = np.arange(len(s) - 21); X.append(dev[i]); Y.append((s[i + 21] - s[i + 1]) / o["sd"])
    X, Y = np.concatenate(X), np.concatenate(Y); return np.polyfit(X, Y, 1)[0]


b = slope(); nul = np.array([slope(pd.Series(rng.choice([-1.0, 1.0], len(D)), D)) for _ in range(NSUR)]); z = (b - nul.mean()) / nul.std()
say(f"(a) {len(obs)} pair-periods (20 per half-year, 2002-2012): slope of the next-20-day spread change on the deviation from the formation mean {b:+.3f} "
    f"(martingale null {nul.mean():+.3f}, sd {nul.std():.3f}) -> z {z:+.1f}")
for o in obs:
    s = o["s0"] + np.cumsum(o["inc"]); dev = (s - o["m"]) / o["sd"]; i, pos = 0, None
    while i < len(s) - 1:
        if pos is None and abs(dev[i]) >= 2:
            pos = dict(q=-np.sign(dev[i]), fill=i + 1); i += 1; continue
        if pos is not None and (pos["q"] * dev[i] >= 0 or i == len(s) - 2):
            e, x = pos["fill"], min(i + 1, len(s) - 1); g = pos["q"] * (s[x] - s[e]); c = (o["qs"][e] + o["qs"][x]) / 2
            trades.append(dict(period=o["period"], gross=g, cost=c, net=g - c, days=x - e)); pos = None
        i += 1
tr = pd.DataFrame(trades); per = tr.groupby("period").net.mean(); t = per.mean() / (per.std() / np.sqrt(len(per)))
say(f"(b) Gatev rule, one-day wait: {len(tr)} trades, mean gross {tr.gross.mean() * 1e4:+.0f} bp, mean cost {tr.cost.mean() * 1e4:.0f} bp, mean net {tr.net.mean() * 1e4:+.0f} bp, "
    f"win {np.mean(tr.net > 0):.0%}, median {tr.days.median():.0f} days; per-period mean net t {t:+.1f} over {len(per)} periods")
say("    by year (mean net bp): " + " ".join(f"{y}:{v * 1e4:+.0f}" for y, v in tr.groupby(tr.period.dt.year).net.mean().items()))
say(f"VERDICT: {'TRADABLE' if z <= -3 and tr.net.mean() > 0 and t >= 2 else 'not tradable as specified'}")
(REPO_ROOT / "results" / "20261025_sweep" / "equity_pairs.txt").write_text("\n".join(L) + "\n")
