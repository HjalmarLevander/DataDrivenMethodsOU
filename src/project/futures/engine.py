"""Day-by-day trading engine for the butterfly strategy: a $ book over many flies, one MCMC posterior per fly
(or, with method="mle", the same rule on the single AR(1) MLE: the band at the point estimate, all-or-nothing vote).

Each fly (one contract year of one butterfly) only ever sees the prices pushed to it, one close at a time; the only
forward information is the exchange calendar (days to expiry, whether a next session exists).  Each close, in order:
  1. book: mark open positions to today's settlement; close those due today (target hit yesterday, cap, or expiry);
     then margin_step(): if equity < maintenance margin, cut every position pro rata until equity covers initial margin;
  2. book: fill yesterday's signals if today's edge is >= keep x the signal-day edge.  Size = min(W x lev x equity,
     leverage room, margin room), each net of the entry cost; cut to `part` of the thinnest leg's 20-day median
     volume; whole lots if lots = nearest.  Half the round-trip cost is paid now, half at the exit;
  3. each fly: add today's close to its posterior, and if it may trade tomorrow take Bertram's band per draw (cost +
     delta ticks of slippage per contract per side) and signal if >= vote of the draws put X beyond it.  The target
     mu (median draw) is frozen at the signal.
Exit: X back at mu (checked at a close, traded at the next), cap sessions (null = no cap), or the last session kept.
All settings: configs/config.yaml, section flies.   Usage: python -m project.futures.engine --period test --method both
"""
import argparse
from dataclasses import dataclass

import numpy as np
import pandas as pd

from project import evaluation as E
from project.models import m_star
from project.paths import config

from .mcmc import GRID, VolMH, VolRatio


def mle_ar1(S, N):
    """Plain AR(1) MLE (beta = 0) from the six sums S = (n, Sa, Sb, Saa, Sbb, Sab) and the pair count N:
    (kappa, stationary sd, mu), or None if the fit is not mean reverting."""
    n, Sa, Sb, Saa, Sbb, Sab = S
    with np.errstate(all="ignore"):
        phi = (Sab - Sa * Sb / n) / (Saa - Sa * Sa / n)
        c = (Sb - phi * Sa) / n
        sd2 = (Sbb - 2 * phi * Sab - 2 * c * Sb + phi * phi * Saa + 2 * c * phi * Sa + n * c * c) / N
    if not (0 < phi < 1 and sd2 > 0):
        return None
    return -np.log(phi), np.sqrt(sd2 / (1 - phi ** 2)), c / (1 - phi)


@dataclass
class Signal:
    t: int
    side: int
    mu: float
    c: float          # round-trip cost (price units), what is paid
    ce: float         # cost the decision uses (c + slippage allowance)
    edge0: float
    vote: float
    hl: float


class Fly:
    """One fly-year: sees one close at a time."""

    def __init__(self, i, g, cfg, method):
        P, R = cfg["posterior"], cfg["rule"]
        self.i, self.name = i, f"{g['fly']}'{str(g['year'])[2:]}"
        self.pv, self.tk, self.n = g["pv"], g["tk"], len(g["date"])
        W, N, L = (p.copy() if isinstance(p, np.ndarray) else p for p in g["prior"])
        j0 = int(np.argmin(np.abs(GRID)))
        m = W[j0, 2] / W[j0, 0]
        self.post = VolMH((m, np.sqrt(max(W[j0, 4] / W[j0, 0] - m * m, 1e-12))), W, N, L, P["draws"])
        self.rng, self.vr = np.random.default_rng([g["seed"], g["year"]]), VolRatio()
        self.slip_c = 2 * R["delta"] * 4 * cfg["cost"]["tick"][g["tk"]] / g["pv"]
        self.cost, self.start, self.last = cfg["cost"]["per_side"], P["start"], P["last"]
        self.method, self.vote, self.k = method, R["vote"], R["k"]
        self.t, self.x, self.r, self.pending, self.raw = -1, None, None, None, None

    def close(self, y1, y2, dte_next, ok, trade_ok):
        """Today's settlement.  dte_next: sessions-to-expiry of the next session (None if today is the last)."""
        self.t += 1
        x, r = y1 - y2, self.vr.push(y1 - y2)
        if self.t > 0:
            self.post.add(self.x, x, self.r)
        self.x, self.r, self.gross = x, r, (abs(y1) + abs(y2)) * self.pv
        self.pending, self.raw = None, None
        if self.t < self.start or dte_next is None or dte_next > self.last or not ok:
            return
        c = 2 * self.cost * (abs(y1) + abs(y2))
        ce = c + self.slip_c
        if self.method == "mle":
            est = mle_ar1(self.post.W[int(np.argmin(np.abs(GRID)))], self.post.N)
            if est is None or not trade_ok:
                return
            k, s, mu = est
            z = (x - mu) / m_star(s, ce)
            side = -1 if z >= self.k else (1 if z <= -self.k else 0)
            if side:
                self.pending = Signal(self.t, side, mu, c, ce, side * (mu - x) - ce, 1.0, np.log(2) / k)
            return
        k, s, mu, beta = self.post.draws(self.rng)
        st = s * r ** beta
        self.raw = (k, st, mu)
        z = (x - mu) / m_star(st, ce)
        vs, vl = np.mean(z >= 1), np.mean(z <= -1)
        side = -1 if vs >= vl else 1
        if max(vs, vl) >= self.vote and trade_ok:
            mu_m = float(np.median(mu))
            self.pending = Signal(self.t, side, mu_m, c, ce, side * (mu_m - x) - ce, max(vs, vl), np.log(2) / np.median(k))


@dataclass
class Position:
    fly: Fly
    sig: Signal
    lots: float
    f: int
    lot_cost: float                  # $ to open or close one lot
    exit_at: int = -1
    pnl: float = 0.0
    notional: float = 0.0            # gross notional at the fill
    target: float = 0.0              # lots before rounding and hard limits
    worst: float = 0.0               # deepest mark-to-market loss of the trade, as a share of book equity
    worst_day: object = None


def margin_step(book, maint_per_lot, init_mult):
    """Margin call: if equity < maintenance margin of the open book, cut every position pro rata until equity, after
    paying the cut's cost, covers initial margin (init_mult x maintenance).  maint_per_lot: {fly index: $ per lot}.
    Returns the cost paid (already taken from equity and from each position's P&L)."""
    m = sum(p.lots * maint_per_lot[i] for i, p in book.open.items())
    if not book.open or book.equity >= m:
        return 0.0
    C = sum(p.lots * p.lot_cost for p in book.open.values())
    I = init_mult * m                                      # keep f: E - (1-f) C = f x initial
    f = min(max((book.equity - C) / (I - C), 0.0), 1.0) if I > C else 0.0
    paid = 0.0
    for p in book.open.values():
        c = p.lots * (1 - f) * p.lot_cost
        p.lots *= f
        p.pnl -= c
        paid += c
        book.equity -= c
    book.calls.append((book.day, m / (book.equity + (1 - f) * C), 1 - f))
    book._say(1, book.day, f"MARGIN CALL  equity ${book.equity / 1e6:.3f}M < maintenance ${m / 1e6:.3f}M"
                           f"  -> cut every position by {1 - f:.1%}")
    return paid


class Engine:
    def __init__(self, G, lo, hi, method="mcmc", cfg=None, verbose=0):
        cfg = cfg or config()["flies"]
        self.G, self.lo, self.hi, self.cfg = G, lo, hi, cfg
        b, R, M = cfg["book"], cfg["rule"], cfg["margin"]
        self.lev, self.W, self.part, self.lot_rule = b["lev"], b["W"], b["part"], b["lots"]
        self.keep, self.cap = R["keep"], R["cap"]
        self.slip, self.tick = cfg["cost"]["slip_ticks"], cfg["cost"]["tick"]
        self.capital = self.equity = float(b["capital"])
        self.model = M["model"]
        self.mpar = M.get(self.model, {})
        self.init_mult = self.mpar.get("init_mult", 1.0)
        self.flies = [Fly(i, g, cfg, method) for i, g in enumerate(G)]
        self.idx = [dict(zip(g["date"], range(len(g["date"])))) for g in G]
        self.gross = [(np.abs(g["y1"]) + np.abs(g["y2"])) * g["pv"] for g in G]
        self.open, self.busy, self.log, self.trades, self.calls = {}, {}, [], [], []
        self.keep_draws, self.draws = set(), {}
        self.verbose, self.day = verbose, None

    @classmethod
    def for_period(cls, period, method="mcmc", cfg=None, markets=None, verbose=0):
        from . import universe as U
        cfg = cfg or config()["flies"]
        return cls(*U.load(period, cfg, markets), method=method, cfg=cfg, verbose=verbose)

    def gross_open(self, today):
        """Open gross notional at today's prices (a fly with no quote today: at its fill-day price)."""
        return sum(p.lots * self.gross[i][today.get(i, p.f)] for i, p in self.open.items())

    def maint_lot(self, i, t):
        """Maintenance margin of one lot of fly i at close t ($)."""
        if self.model == "gross_pct":
            return self.mpar["rate"] * self.gross[i][t]
        if self.model == "span":
            s = self.G[i]["scan"][t]
            return self.mpar["mult"] * self.G[i]["pv"] * (s if np.isfinite(s) else np.nanmax(self.G[i]["scan"][:t + 1], initial=0))
        return 0.0

    def maint(self, today):
        return sum(p.lots * self.maint_lot(i, today.get(i, p.f)) for i, p in self.open.items())

    def lot_cost(self, fl, sig):
        """Cost of opening or closing one lot ($): half the round-trip cost plus slippage on the four contracts."""
        return sig.c / 2 * fl.pv + self.slip * 4 * self.tick[fl.tk]

    def run(self):
        for day in np.unique(np.concatenate([g["date"] for g in self.G])):
            self.step(day)
            if day > self.hi and not self.open:
                break
        L = pd.DataFrame(self.log, columns=["date", "equity", "pnl", "n_open", "gross", "maint"]).set_index("date")
        return L, pd.DataFrame(self.trades)

    def step(self, day):
        self.day = day
        today = {i: ix[day] for i, ix in enumerate(self.idx) if day in ix}
        book = day > self.lo
        pnl = 0.0
        # 1. mark and close
        for i, p in list(self.open.items()):
            if i not in today:
                continue
            fl, g, t = p.fly, self.G[i], today[i]
            x = g["y1"][t] - g["y2"][t]
            d = p.sig.side * (x - fl.x) * fl.pv * p.lots              # fl.x is still yesterday's close here
            p.pnl += d
            pnl += d
            if p.pnl / self.equity < p.worst:
                p.worst, p.worst_day = p.pnl / self.equity, day
            if t == p.exit_at or t == fl.n - 1:
                why = "target" if t == p.exit_at and p.sig.side * (fl.x - p.sig.mu) >= 0 else "cap" if t == p.exit_at else "expiry"
                pnl -= p.lots * (p.sig.c / 2 * fl.pv + self.slip * 4 * self.tick[fl.tk])
                p.pnl -= p.lots * p.sig.c * fl.pv + 2 * self.slip * 4 * self.tick[fl.tk] * p.lots
                del self.open[i]
                self.busy[i] = t + 1
                self.trades.append({"fly": fl.name, "signal": g["date"][p.sig.t], "entry": g["date"][p.f], "exit": day,
                                        "side": p.sig.side, "x_entry": g["y1"][p.f] - g["y2"][p.f], "mu": p.sig.mu, "pv": fl.pv,
                                        "vote": p.sig.vote, "hl": p.sig.hl, "notional": p.notional,
                                        "bp": p.pnl / p.notional * 1e4 if p.notional else np.nan, "lots": p.lots,
                                        "hold": t - p.f, "why": why, "pnl": p.pnl, "worst": p.worst, "worst_day": p.worst_day,
                                        "target_lots": p.target})
                self._say(1, day, f"EXIT  {why:6s} {fl.name:22s} held {t - p.f:3d}d  P&L {p.pnl:+10,.0f}")
            elif p.exit_at < 0 and t > p.f and (p.sig.side * (x - p.sig.mu) >= 0 or (self.cap and t - p.f >= self.cap)):
                p.exit_at = t + 1
        self.equity += pnl
        if self.model != "none" and self.open:
            pnl -= margin_step(self, {i: self.maint_lot(i, today.get(i, p.f)) for i, p in self.open.items()}, self.init_mult)
        # 2. fill yesterday's signals
        if book:
            eq0, free = self.equity, self.lev * self.equity - self.gross_open(today)
            mfree = self.equity - self.init_mult * self.maint(today) if self.model != "none" else np.inf
            for fl in self.flies:
                sig = fl.pending
                if sig is None or fl.i not in today or sig.t < self.busy.get(fl.i, -1) or fl.i in self.open:
                    continue
                g, t = self.G[fl.i], today[fl.i]
                x = g["y1"][t] - g["y2"][t]
                e1 = sig.side * (sig.mu - x) - sig.ce
                if not (e1 > 0 and e1 >= self.keep * max(sig.edge0, 0)):
                    continue
                want = self.W * self.lev * eq0
                capv = np.nanmin(g["vol"][sig.t] / np.array([1, 2, 1]))
                c1 = self.lot_cost(fl, sig)
                # room per lot, net of the entry cost: gross <= lev x equity, equity >= initial margin of the book
                room = min(max(free, 0) / (fl.gross + self.lev * c1),
                           max(mfree, 0) / (self.init_mult * self.maint_lot(fl.i, t) + c1) if self.model != "none" else np.inf)
                lots = min(want / fl.gross, room)
                lots = min(lots, self.part * capv) if np.isfinite(capv) else 0.0
                target = lots
                if self.lot_rule == "nearest" and lots > 0:
                    n = np.floor(lots + 0.5)                     # nearest whole fly (n, -2n, n); 0.5 rounds up
                    if n > 1.5 * lots:                           # risk cap: never more than 1.5x the target
                        n = np.floor(lots)
                    lots = min(n, np.floor(min(room, self.part * capv)))
                if lots <= 0 or free <= 0:
                    continue
                self.open[fl.i] = Position(fl, sig, lots, t, c1, notional=lots * fl.gross, target=target)
                free -= lots * (fl.gross + self.lev * c1)
                if self.model != "none":
                    mfree -= lots * (self.init_mult * self.maint_lot(fl.i, t) + c1)
                self.equity -= lots * c1
                pnl -= lots * c1
                self._say(1, day, f"OPEN  {'long ' if sig.side > 0 else 'short'}  {fl.name:22s} ${lots * fl.gross / 1e6:5.2f}M"
                                  f"  vote {sig.vote:.0%}  hl {sig.hl:5.1f}d  edge kept {e1 / sig.edge0:.0%}")
        # 3. each fly learns today's close and may signal for tomorrow
        for i, t in today.items():
            g, fl = self.G[i], self.flies[i]
            fl.close(g["y1"][t], g["y2"][t], g["dte"][t + 1] if t + 1 < fl.n else None, g["ok"][t], self.lo < day <= self.hi)
            if fl.raw is not None and (fl.name, day) in self.keep_draws:
                self.draws[(fl.name, day)] = fl.raw
        if book:
            self.log.append((day, self.equity, pnl, len(self.open), self.gross_open(today), self.maint(today)))

    def _say(self, level, day, msg):
        if self.verbose >= level:
            print(f"{str(day)[:10]}  {msg}")


def posterior_draws(period, keys, cfg=None, markets=None):
    """Raw MCMC draws (kappa, s_t, mu) on chosen decision days, keys = [(fly name, np.datetime64 day)], for the funnel
    figure.  Read only: the run is the ordinary MCMC run."""
    e = Engine.for_period(period, "mcmc", cfg, markets)
    e.keep_draws = set(keys)
    e.run()
    return e.draws


def returns(L, capital, hi):
    """Daily book returns over the period (the wind-down after its last day is dropped)."""
    L = L[L.index <= hi].set_index(pd.to_datetime(L.index[L.index <= hi]))
    return L, L.equity.pct_change().fillna(L.equity.iloc[0] / capital - 1)


def main():
    a = argparse.ArgumentParser(description="Run the butterfly book on one period (settings: configs/config.yaml, flies)")
    a.add_argument("--period", default="test", choices=("train", "test", "oos"))
    a.add_argument("--method", default="both", choices=("mcmc", "mle", "both"))
    a.add_argument("--markets", default=None, help="comma list, e.g. LE,HE,GF (default: all selected)")
    a.add_argument("--save", default=None, help="write SAVE_<method>_{trades,daily}.csv")
    a.add_argument("-v", "--verbose", type=int, default=0)
    o = a.parse_args()
    cfg, R = config()["flies"], {}
    for m in (("mcmc", "mle") if o.method == "both" else (o.method,)):
        e = Engine.for_period(o.period, m, cfg, o.markets and o.markets.split(","), o.verbose)
        L, T = e.run()
        if o.save:
            T.to_csv(f"{o.save}_{m}_trades.csv", index=False)
            L.to_csv(f"{o.save}_{m}_daily.csv")
        L, R[m] = returns(L, e.capital, e.hi)
        s = E.book_summary(L, T, R[m], e.calls)
        print(f"\n=== {m.upper()}  {o.period}: {s['trades']} trades, Sharpe {s['sharpe']:.2f}, {s['ret_yr']:.1%}/yr, "
              f"max DD {s['max_dd']:.1%}, avg gross {s['avg_gross']:.1f}x, margin calls {s['calls']}")
        E.risk_report(L, T, e.calls, cfg["margin"]["model"])
        E.significance(R[m], T)
    if len(R) == 2:
        d, lo, hi = E.paired_sharpe(R["mcmc"], R["mle"])
        print(f"\nMCMC - MLE Sharpe {d:+.2f}, 90% CI [{lo:+.2f}, {hi:+.2f}] (paired 21-day block bootstrap, 2000 draws)")


if __name__ == "__main__":
    main()
