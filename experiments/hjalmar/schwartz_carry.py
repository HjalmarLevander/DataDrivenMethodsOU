"""Time-to-expiry-aware expected-P&L gate (pre-registered, DECISIONS 2026-10-24).  Development 2010-2017, check 2006-10..2009-12.

Every 5 sessions: fit the Schwartz one-factor model with seasonals on the trailing 252 sessions of the whole curve (tau <= 1y,
traded the session before, not stale). When flat at close t, the proposal's contract (nearest eligible): per posterior draw
E = premium (e^{-kappa(tau-a-h)} - e^{-kappa(tau-a)}), a = 1 session to the fill, h = min(20, left - lag - buffer).
Enter q = sign(median E) iff P(qE > c) >= p0. Exit at the hold or the delivery buffer. Costs c/2 per fill.
Usage: python schwartz_carry.py OUT_DIR
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from ouspread.backtest.proposal import Config
from ouspread.data.pull import REPO_ROOT, calendar, eligible_table, pair_panel
from ouspread.models import schwartz as sw

cfg, YEAR = Config(), 252.0
CAL = calendar(); POS = pd.Series(np.arange(len(CAL)), CAL)


def window_data(p, at):
    j = POS[at]; d = p[(p.date > CAL[max(j - 252, 0)]) & (p.date <= at) & p.vol_ok & ~p.stale & (p.left >= 1) & (p.left <= 252)]
    d = d.sort_values("date"); s = POS[d.date].values; s -= s[0]
    return sw.pack(d.level.values, d.left.values / YEAR, (d.M.dt.month.values - 1), s)


def fit_one(kind, at):
    try:
        return at, sw.fit(window_data(pair_panel(kind), at), np.random.default_rng([ord(kind), at.toordinal()]))
    except Exception as e:                                               # recorded, never silently dropped
        return at, {"converged": False, "error": repr(e)}


def fits(kind, start, end):
    cache = REPO_ROOT / "data" / "cache" / f"schwartz_{kind}_w252_v2.pkl"; got = pickle.loads(cache.read_bytes()) if cache.exists() else {}
    days = CAL[(CAL >= pd.Timestamp(start)) & (CAL <= pd.Timestamp(end))]
    todo = [t for t in days if POS[t] % cfg.refit == 0 and t not in got]
    for k in range(0, len(todo), 96):                                    # save as we go
        got.update(Parallel(n_jobs=-1)(delayed(fit_one)(kind, t) for t in todo[k:k + 96]))
        cache.parent.mkdir(exist_ok=True); cache.write_bytes(pickle.dumps(got)); print(kind, len(got), "fits", flush=True)
    bad = [a for a, f in got.items() if "error" in f]
    if bad:
        print(f"{kind}: {len(bad)} fits failed, first {bad[0].date()}: {got[bad[0]]['error']}")
    return got


def backtest(kind, post, start, end, p0=0.8, c=cfg.cost):
    p = pair_panel(kind); lvl = p.set_index(["M", "date"]).level; left = p.set_index(["M", "date"]).left
    el = eligible_table(kind, cfg.need_left); days = CAL[(CAL >= pd.Timestamp(start)) & (CAL <= pd.Timestamp(end))]
    anchors = np.array(sorted(post)); pnl, trades, pos = pd.Series(0.0, days), [], None
    for i, t in enumerate(days):
        if pos is not None:                                              # mark to market inside the held contract
            x = lvl.get((pos["M"], t), np.nan)
            if np.isfinite(x):
                pnl[t] += pos["q"] * (x - pos["last"]); pos["last"] = x
            if i == pos["exit_i"]:
                pnl[t] -= c / 2; trades.append({**pos, "exit": x, "net": pos["q"] * (x - pos["entry"]) - c}); pos = None
            continue
        if t not in el.index or i + 1 >= len(days):
            continue
        M = el[t]; a = anchors[anchors <= t]
        if not len(a):
            continue
        f = post[a[-1]]
        if not f["converged"]:
            continue
        lt = int(left[M, t]); h = min(cfg.hold, lt - cfg.lag - cfg.buffer)
        E = sw.expected_change(f, lt / YEAR, cfg.lag / YEAR, h / YEAR); q = int(np.sign(np.median(E)))
        prob = float(np.mean(q * E > c))
        if prob >= p0:
            x = lvl.get((M, days[i + 1]), np.nan)
            if np.isfinite(x):
                pos = dict(M=M, q=q, signal=t, entry=x, last=x, exit_i=min(i + 1 + h, len(days) - 1), prob=prob, E_med=float(np.median(E)),
                           premium=float(np.median(f["premium"])), hl=float(np.median(np.log(2) / f["kappa"] * YEAR)))
                pnl[days[i + 1]] -= c / 2
    return pnl, pd.DataFrame(trades)


def fit_check(kind, post, start, end):
    """sigma_e against the front contract's daily move; iid noise of that size would make daily changes revert (lag-1 autocorr
    about -sigma_e^2 / var(daily change)) -- if they don't, the misfit is persistent curve shape, not noise."""
    p = pair_panel(kind); el = eligible_table(kind, cfg.need_left); rows = []
    for at in sorted(a for a in post if pd.Timestamp(start) <= a <= pd.Timestamp(end) and "error" not in post[a]):
        M = el.get(at)
        if M is None:
            continue
        s = p[(p.M == M) & (p.date <= at)].level.values[-253:]; d = np.diff(s)
        rows.append((np.median(post[at]["sigma_e"]), d.std(), np.corrcoef(d[1:], d[:-1])[0, 1], np.median(np.log(2) / post[at]["kappa"] * YEAR),
                     np.std(post[at]["premium"]), post[at]["converged"]))
    r = pd.DataFrame(rows, columns=["sig_e", "sd_move", "ac1", "hl", "sd_prem", "conv"])
    return (f"  sigma_e median {r.sig_e.median():.2f} vs front daily move sd {r.sd_move.median():.2f} $/bbl (iid noise that size alone would give "
            f"daily moves sd >= {np.sqrt(2) * r.sig_e.median():.2f}) | lag-1 autocorr of daily moves {r.ac1.median():+.2f} (iid noise would push it toward -0.5) | half-life median {r.hl.median():.0f} sessions "
            f"(5-95%: {r.hl.quantile(.05):.0f}-{r.hl.quantile(.95):.0f}) | posterior sd of premium median {r.sd_prem.median():.1f} $/bbl | converged {r.conv.mean():.0%}")


def calibration(kind, post, start, end):
    """Every 20th session, all eligible days: realised change from fill over the hold on the model's predicted median E."""
    p = pair_panel(kind); lvl = p.set_index(["M", "date"]).level; left = p.set_index(["M", "date"]).left
    el = eligible_table(kind, cfg.need_left); anchors = np.array(sorted(post)); xs, ys = [], []
    days = CAL[(CAL >= pd.Timestamp(start)) & (CAL <= pd.Timestamp(end))]
    for t in days[::20]:
        if t not in el.index:
            continue
        M, lt = el[t], int(left[el[t], t]); h = min(cfg.hold, lt - cfg.lag - cfg.buffer); j = POS[t]
        if not (anchors <= t).any() or "error" in post[anchors[anchors <= t][-1]]:
            continue
        f = post[anchors[anchors <= t][-1]]
        if "error" in f:
            continue
        E = np.median(sw.expected_change(f, lt / YEAR, cfg.lag / YEAR, h / YEAR))
        a, b = lvl.get((M, CAL[j + 1]), np.nan), lvl.get((M, CAL[j + 1 + h]), np.nan)
        if np.isfinite(a) and np.isfinite(b):
            xs.append(E); ys.append(b - a)
    x, y = np.array(xs), np.array(ys); X = np.c_[np.ones_like(x), x]; beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ beta; se = np.sqrt(np.diag(np.linalg.inv(X.T @ X)) * e.var(ddof=2))
    return f"  calibration (n={len(x)}): realised = {beta[0]:+.2f} + {beta[1]:+.2f} x predicted (se {se[1]:.2f}; t vs 0 {beta[1] / se[1]:+.2f}); predicted E sd {x.std():.2f}, realised sd {y.std():.2f}"


def summary(pnl, tr):
    sd = pnl.std(); yr = pnl.groupby(pnl.index.year).sum()
    s = f"Sharpe {np.sqrt(252) * pnl.mean() / sd if sd > 0 else np.nan:+.2f}, {len(tr)} trades, net {pnl.sum():+.1f} $/bbl"
    if len(tr):
        s += f", win {np.mean(tr.net > 0):.0%}, long {np.mean(tr.q > 0):.0%}"
    return s, " ".join(f"{y % 100:02d}:{v:+.1f}" for y, v in yr.items())


if __name__ == "__main__":
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    for kind, name in (("G", "gasoline"), ("D", "distillate")):
        post = fits(kind, "2006-10-01", "2017-12-31"); print(f"\n=== {name}: {len(post)} fits ===")
        print("fit check 2010-17:"); print(fit_check(kind, post, "2010-01-01", "2017-12-31"))
        print(calibration(kind, post, "2010-01-01", "2017-12-31")); print(calibration(kind, post, "2006-10-01", "2009-12-31").replace("calibration", "calibration 2006-09"))
        for p0 in (0.8, 0.5, 0.6, 0.7, 0.9):
            for c in ((cfg.cost, 0.10, 0.20) if p0 == 0.8 else (cfg.cost,)):
                pnl, tr = backtest(kind, post, "2010-01-01", "2017-12-31", p0, c); s, yr = summary(pnl, tr)
                pre = summary(*backtest(kind, post, "2006-10-01", "2009-12-31", p0, c))[0] if c == cfg.cost else ""
                print(f"  p0 {p0} c {c:.2f}{' (primary)' if p0 == 0.8 and c == cfg.cost else ''}: {s} | by year {yr}" + (f" | 2006-09: {pre}" if pre else ""))
                if p0 == 0.8 and c == cfg.cost:
                    tr.to_csv(out / f"trades_{kind}.csv", index=False); pnl.to_csv(out / f"pnl_{kind}.csv")
        prem = pd.DataFrame({a: {"premium_med": np.median(f["premium"]), "premium_sd": np.std(f["premium"]), "hl": np.median(np.log(2) / f["kappa"] * YEAR),
                                 "mu_Q": np.median(f["mu_Q"]), "mu_P": np.median(f["mu_P"])} for a, f in post.items() if "error" not in f}).T.sort_index()
        prem.to_csv(out / f"posterior_{kind}.csv")
