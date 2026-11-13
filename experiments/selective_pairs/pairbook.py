"""The selective pairs book (pre-registered in report/research_log/DECISIONS.md, 2026-11-07): shared by both universes.

A pair-period has a formation window (F sessions) and a trading window (T sessions). Everything the rules use at the close of day t
comes from data up to t; orders fill at the close of t + 1.
"""
import numpy as np
from scipy.stats import norm

from project.online import LOG2, PathMCMC

FORM, TRADE, K, Z_IN, Z_STOP, HOLD = 504, 126, 60, 1.5, 4.0, 20


def ssd_top(index, groups, k, exclude=()):
    """Gatev distance: the k pairs (i, j) with the smallest sum of squared differences of formation-normalised total-return indices,
    pairs only within a group. index: (F, n) array normalised to 1 at the window start; groups: length-n labels."""
    cand = []
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        if len(idx) < 2:
            continue
        X = index[:, idx]
        sq = (X * X).sum(0)
        D = sq[:, None] + sq[None, :] - 2 * X.T @ X
        a, b = np.triu_indices(len(idx), 1)
        cand += [(D[i, j], idx[i], idx[j]) for i, j in zip(a, b)]
    cand = [c for c in sorted(cand) if (c[1], c[2]) not in exclude and (c[2], c[1]) not in exclude]
    return [(i, j) for _, i, j in cand[:k]]


def ou_diagnostics(s_form, seed):
    """Posterior median permanent share w and half-life of the formation spread (moving-centre MCMC, prior from the window)."""
    th = PathMCMC(chains=16, rng=np.random.default_rng(seed)).run(s_form, iters=3000, warmup=1500, thin=5).reshape(-1, 3)
    h, s, q = th.T
    w = q / (s ** 2 * -np.expm1(-2 * LOG2 / h) + q)
    return float(np.median(w)), float(np.median(h))


def signals_z(s, F):
    """60-session rolling centre and sd of the spread, data up to t."""
    c = np.cumsum(np.r_[0, s]); c2 = np.cumsum(np.r_[0, s * s])
    m = np.full(len(s), np.nan); sd = np.full(len(s), np.nan)
    mu = (c[60:] - c[:-60]) / 60
    m[59:] = mu
    sd[59:] = np.sqrt(np.maximum((c2[60:] - c2[:-60]) / 60 - mu * mu, 1e-18))
    return m, sd


def trade_pair(s, rY, rX, beta, qY, qX, F, centre, entry, stop, vix=None, news=True, hold=HOLD, vix_scale=False):
    """Daily net and gross returns (per unit of gross notional) over the trading window s[F:], and the trades.
    s: spread over formation + trading (NaN after a delisting). rY, rX, qY, qX, vix: arrays over the trading window only.
    centre, entry, stop: arrays over formation + trading (entry and stop as distances from the centre)."""
    T = len(rY)
    g = 1 + abs(beta)
    dsd = np.nanstd(np.diff(s[:F]))
    net, gross = np.zeros(T), np.zeros(T)
    trades = []
    pos = size = 0.0
    order, held, entry_day, cost_in, pnl_trade = 0, 0, -1, 0.0, 0.0
    alive = np.isfinite(rY) & np.isfinite(rX)
    last = np.flatnonzero(alive)[-1] if alive.any() else -1            # after this day a leg has delisted
    rY, rX = np.nan_to_num(rY), np.nan_to_num(rX)                      # a missing day before that earns 0
    for t in range(T):
        if t > last:
            break
        r = size * pos * (rY[t] - beta * rX[t]) / g          # position held from the previous close
        net[t] = gross[t] = r
        pnl_trade += r
        fill_cost = lambda: size * 0.5 * (qY[t] + abs(beta) * qX[t]) / g
        if order != 0:                                          # orders placed at the previous close fill now
            c = fill_cost()
            net[t] -= c
            if order == 2:                                      # exit
                trades.append(dict(entry=entry_day, exit=t, gross=pnl_trade, cost=cost_in + c, net=pnl_trade - cost_in - c))
                pos, size, held = 0.0, 0.0, 0
            else:                                               # entry
                pos, held, entry_day, cost_in, pnl_trade = float(order), 0, t, c, 0.0
            order = 0
            if pos == 0:
                continue                                        # no new decision on an exit fill day
        k = F + t
        if t == last or t == T - 1:                             # period end or delisting: close at this close
            if pos != 0:
                c = fill_cost()
                net[t] -= c
                trades.append(dict(entry=entry_day, exit=t, gross=pnl_trade, cost=cost_in + c, net=pnl_trade - cost_in - c))
            break
        d = s[k] - centre[k]
        if pos != 0:
            held += 1
            if np.sign(d) != -pos or held >= hold or abs(d) >= stop[k]:
                order = 2
        elif np.isfinite(d) and abs(d) >= entry[k] and t < T - 2:
            ok = True
            if news:
                mv = np.diff(s[k - 5:k + 1])
                j = mv[np.argmax(np.abs(mv))]
                tot = s[k] - s[k - 5]
                ok = not (abs(j) > 3 * dsd and np.sign(j) == np.sign(tot) and abs(j) >= 0.5 * abs(tot))
            if ok:
                order = -int(np.sign(d))
                size = min(vix[t] / 20, 2.0) if vix_scale else 1.0
    return net, gross, trades


def sharpe(r):
    r = np.asarray(r)
    return r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else np.nan
