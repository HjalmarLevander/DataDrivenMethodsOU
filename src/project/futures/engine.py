"""The daily loop, one contract year of one butterfly at a time (X = y1 - y2 = leg1 - 2 leg2 + leg3).

At each close t (from session START, while the next session is >= 41 before expiry and the gate is open):
  1. add the pair (X_{t-1}, X_t) to the six AR(1) sums S (this year, plus earlier years scaled to PRIOR_N sessions);
  2. method "mcmc": ND posterior draws of (kappa, s, mu) from mcmc.SeqMH;  method "mle": the single AR(1) estimate;
  3. Bertram's band per draw: z = (X_t - mu) / m*(s, c), c = round-trip cost; enter short if >= VOTE of draws have
     z >= 1, long if >= VOTE have z <= -1 (the MLE's vote is all or nothing);
  4. fill at close t+1; exit at the opposite band (median draw, frozen at entry), after CAP sessions, or at the last
     session kept; COST = 2.5 bp of each leg's notional per side.
Returns daily P&L in price units (x the contract's point value for USD) and the trade list.
"""
import numpy as np
import pandas as pd

from project.models import m_star
from project.online import pair_terms

from .mcmc import SeqMH

COST, ND, VOTE, CAP, START, LAST, PRIOR_N = 2.5e-4, 500, 0.7, 63, 20, -41, 250
SEED_KEY = {"mcmc": 3, "mle": 5}       # the research runs' variant ids, kept so results reproduce exactly


def ar1_point(S):
    """Conditional MLE of the AR(1) from the sums -> (kappa, s, mu) repeated ND times; NaN if it does not revert."""
    n, Sa, Sb, Saa, Sbb, Sab = S
    phi = (Sab - Sa * Sb / n) / (Saa - Sa * Sa / n)
    c = (Sb - phi * Sa) / n
    sig2 = (Sbb - 2 * phi * Sab - 2 * c * Sb + phi * phi * Saa + 2 * c * phi * Sa + n * c * c) / n
    ok = 0 < phi < 1 and sig2 > 0
    k, s, mu = (-np.log(phi), np.sqrt(sig2 / (1 - phi * phi)), c / (1 - phi)) if ok else (np.nan,) * 3
    return np.full(ND, k), np.full(ND, s), np.full(ND, mu)


def trade_year(y1, y2, dte, ok, method, prior, rng):
    n, S = len(y1), prior.copy()
    m, sd = prior[2] / prior[0], np.sqrt(max(prior[4] / prior[0] - (prior[2] / prior[0]) ** 2, 1e-12))
    post = SeqMH((m, sd)) if method == "mcmc" else None
    pnl, cost, trades, pos, pend = np.zeros(n), np.zeros(n), [], None, None
    for t in range(1, n):
        S += pair_terms(np.array([y1[t - 1] - y2[t - 1]]), np.array([y1[t] - y2[t]]))[0]
        if pos is not None:
            d = pos["side"] * ((y1[t] - y1[t - 1]) - (y2[t] - y2[t - 1]))
            pnl[t] += d
            pos["acc"] += d
            pos["held"] += 1
            why = pos.get("why") if pos.get("exit_at") == t else ("expiry" if t == n - 1 else None)
            if why:
                cost[t] += pos["c"] / 2
                trades.append(dict(entry=pos["entry"], exit=t, side=pos["side"], hold=pos["held"], gross=pos["acc"],
                                   net=pos["acc"] - pos["c"], why=why, vote=pos["vote"]))
                pos = None
            elif pos.get("exit_at") is None:
                dev = y1[t] - y2[t] - pos["mu"]
                if pos["side"] * dev >= pos["h"]:
                    pos["exit_at"], pos["why"] = t + 1, "target"
                elif pos["held"] >= CAP:
                    pos["exit_at"], pos["why"] = t + 1, "cap"
            continue
        if pend is not None:
            pos, pend = dict(pend, entry=t, acc=0.0, held=0), None
            cost[t] += pos["c"] / 2
            continue
        if t < START or t + 1 >= n or dte[t + 1] > LAST or not ok[t]:
            continue
        if post is not None:
            post.S[0] = S
            k, s, mu = (a[0] for a in post.draws(ND, rng))
        else:
            k, s, mu = ar1_point(S)
        c = 2 * COST * (abs(y1[t]) + abs(y2[t]))
        with np.errstate(invalid="ignore"):
            z = (y1[t] - y2[t] - mu) / m_star(s, c)
        short, long_ = np.nansum(z >= 1) / ND, np.nansum(z <= -1) / ND
        side = -1 if short >= VOTE else (1 if long_ >= VOTE else 0)
        if side:
            f = np.isfinite(s)
            pend = dict(side=side, mu=float(np.median(mu[f])), h=float(m_star(np.median(s[f]), c)), c=c, vote=max(short, long_))
    return pnl, cost, trades


def run(code, insts, method):
    """All contract years of one fly; each year's prior = every earlier, already expired year, scaled to PRIOR_N sessions."""
    from .universe import seed
    base, days, trades = int(np.random.default_rng(seed(code, 0, SEED_KEY[method])).integers(2 ** 63)), [], []
    for g in insts:
        earlier = [e for e in insts if e["date"][-1] < g["date"][0]]
        if not earlier:
            continue
        S = sum(pair_terms((e["y1"] - e["y2"])[:-1], (e["y1"] - e["y2"])[1:]).sum(0) for e in earlier)
        pnl, cost, tr = trade_year(g["y1"], g["y2"], g["dte"], g["ok"], method, S * min(1.0, PRIOR_N / S[0]),
                                   np.random.default_rng([base, g["year"]]))
        days.append(pd.DataFrame({"date": g["date"], "pnl": pnl, "cost": cost}))
        trades += [dict(t, year=g["year"], entry=g["date"][t["entry"]], exit=g["date"][t["exit"]]) for t in tr]
    daily = pd.concat(days).groupby("date").sum() if days else pd.DataFrame(columns=["pnl", "cost"])
    return daily, pd.DataFrame(trades)
