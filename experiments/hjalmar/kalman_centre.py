"""Kalman centre (EM) + the proposal's MCMC on the stretch: the daily loop (DECISIONS 2026-10-24, v2 + amendment).  Development data only.

Every session t from 2008-12-01 (the filter needs recorded centres for the first 252-session stretch window of 2010):
  1. EM (warm start) on every contract row up to t, with kappa = the latest MCMC posterior median strictly before t -> Q, S2, R;
     filter -> each live contract's centre mu_t|t (data up to t) and its gain. Recorded as a trader would have seen it.
  2. On the proposal's anchor days (every 5 sessions of an unchanged candidate contract): the proposal's MCMC (JointMH) on that contract's
     last 252 stretches d_s = X_s - mu_s|s (prior centre 0) -> posterior of kappa, s, centre offset. kappa's median feeds step 1 tomorrow.
Usage: python kalman_centre.py G|D [END]
"""
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ouspread.backtest.proposal import Config, Fits
from ouspread.data.pull import REPO_ROOT, calendar
from ouspread.models import centre as ce
from ouspread.models.mcmc.metropolis import JointMH

kind, END = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "2017-12-31"); START = "2008-12-01"
cfg = Config(); f = Fits(kind, cfg); p = f.panel
x, gap, date = p.level.values.astype(float), p.gap.values.astype(float), p.date.values
code = pd.factorize(p.M)[0]; first = np.r_[True, code[1:] != code[:-1]]
rows_of = p.groupby("M").indices                                              # contract -> row positions, in date order
row = pd.Series(np.arange(len(p)), pd.MultiIndex.from_arrays([p.M, p.date]))
days = calendar(); days = days[(days >= START) & (days <= END)]
OUT = REPO_ROOT / "results" / "20261024_kalman_centre"; OUT.mkdir(parents=True, exist_ok=True)
ck = REPO_ROOT / "data" / "cache" / f"kalman_centre_{kind}{'' if END == '2017-12-31' else '_smoke'}.pkl"


def stretch_fit(M, at, cen):
    """The proposal's MCMC on the contract's last 252 recorded stretches; None if the window is not fully recorded."""
    r = rows_of[M]; r = r[date[r] <= np.datetime64(at)][-cfg.window:]
    if len(r) < cfg.window or not np.isfinite(cen[r]).all():
        return None
    e = JointMH(n_draws=cfg.n_draws, mu_dev=0.0, s_dev=f.s_dev, cost=0.05, likelihood=cfg.likelihood, decay=None)
    q = e.fit(x[r] - cen[r], np.random.default_rng([ord(kind), M.ordinal, at.toordinal()]), gap[r]); d = e.diagnostics()
    return dict(kappa=q.kappa, s=q.s, mu=q.mu, converged=d["converged"])


if ck.exists():
    S = pickle.loads(ck.read_bytes()); print("resuming after", S["t"].date(), flush=True)
else:
    d0 = f.candidate[f.candidate.index <= days[0]].index[-1]
    sel = np.nonzero(date <= np.datetime64(days[0]))[0]; dx = np.diff(x[sel])[~first[sel][1:]]
    dev = x[sel] - pd.Series(x[sel]).groupby(code[sel]).transform("mean").values
    S = dict(t=None, cen=np.full(len(p), np.nan), cenP=np.full(len(p), np.nan), gn=np.full(len(p), np.nan),
             theta=(dx.var() / 2, dev.var(), dx.var() / 2), kappa=float(np.median(f.mcmc(f.candidate[d0], f.anchor[d0])["kappa"])),
             post={}, recs=[], log=[])
cen, cenP, gn, post, recs, log = S["cen"], S["cenP"], S["gn"], S["post"], S["recs"], S["log"]
t0 = time.time()
for n, t in enumerate(days):
    if S["t"] is not None and t <= S["t"]:
        continue
    idx = np.nonzero(date <= np.datetime64(t))[0]
    r = ce.em(x[idx], gap[idx], first[idx], S["kappa"], S["theta"], max_iter=100000 if S["t"] is None else 2000)
    used = S["kappa"]; S["theta"] = (r["Q"], r["S2"], r["R"]); last = np.nonzero(date[idx] == np.datetime64(t))[0]
    cen[idx[last]], cenP[idx[last]], gn[idx[last]] = r["mf"][last, 0], r["Pf"][last, 0], ce.gain(r["mp"], r["Pp"], r["R"], last)
    log.append(dict(date=t, Q=r["Q"], S2=r["S2"], R=r["R"], iters=r["iters"], converged=r["converged"], kappa_used=used, ll=r["ll"], rows=len(idx)))
    if t in f.candidate.index:
        M, at = f.candidate[t], f.anchor[t]
        if t == at:
            post[M, at] = stretch_fit(M, at, cen)
            if post[M, at] is not None:
                S["kappa"] = float(np.median(post[M, at]["kappa"]))                # used by the filter from tomorrow
        q = post.get((M, at)); i = row[M, t]
        if q is not None:
            recs.append(dict(date=t, M=M, at=at, X=x[i], centre=cen[i], P=cenP[i], gain=gn[i], left=int(f.series[M].left[t]), kappa_post=float(np.median(q["kappa"])),
                             s_post=float(np.median(q["s"])), offset=float(np.median(q["mu"])), converged=q["converged"], kappa_used=used))
    S["t"] = t
    if n % 100 == 0:
        print(f"{kind} {t.date()} iters {r['iters']} Q {r['Q']:.4f} S2 {r['S2']:.2f} R {r['R']:.4f} kappa {S['kappa']:.4f} recs {len(recs)} {time.time() - t0:.0f}s", flush=True)
    if n % 250 == 249:
        ck.write_bytes(pickle.dumps(S))
ck.write_bytes(pickle.dumps(S))
pd.DataFrame(recs).to_parquet(OUT / f"centre_{kind}{'' if END == '2017-12-31' else '_smoke'}.parquet"); pd.DataFrame(log).to_parquet(OUT / f"em_log_{kind}{'' if END == '2017-12-31' else '_smoke'}.parquet")
print("done", kind, len(recs), "records", f"{time.time() - t0:.0f}s", flush=True)
