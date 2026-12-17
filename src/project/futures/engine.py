"""Day-by-day trading engine for the butterfly strategy: a $ book over many flies, one MCMC posterior per fly
(or, with method="mle", the same rule on the single AR(1) MLE: the band at the point estimate, all-or-nothing vote;
or, post hoc, method="mleb": the MLE of MCMC's model, with beta, so the band is s x r^beta as for each draw).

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
Sizing (book.size, post hoc): notional (above, the default) | risk: lots = risk x equity / (60-session standard deviation
of the fly's daily change up to the signal close, $ per lot), so every trade has the same typical daily $ move | cap:
the notional size, cut to that when it is larger.  Leverage, margin and volume limits apply as before.
Exit: X back at mu (checked at a close, traded at the next), cap sessions (null = no cap), a stop (X moved against
the trade by stop x its distance to mu at the fill; null = no stop), or the last session kept.
Usage:  python -m project.futures.engine --start 2013 --end 2015 [--method mcmc] [--lev 40] [--vote 0.6 ...]
   or:  from project.futures.engine import run;  run(2013, 2015, method="mcmc", lev=40)
Unset settings come from configs/config.yaml (section flies).  Prints the risk report and saves a figure (equity,
drawdown, leverage, margin) to results/extension/figures/run_<years>.png.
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


def mle_beta(W, N, L):
    """MLE of the running-vol model MCMC uses, X_t - mu = phi (X_{t-1} - mu) + sd_d r_{t-1}^beta eps, with beta
    profiled over GRID (post hoc).  For a fixed beta the likelihood is a weighted AR(1) regression (weights r^(-2 beta),
    the sums W[j]): mle_ar1's formulas with n the sum of weights give phi, c and sd_d^2 = weighted RSS / N, and the
    profile log-likelihood is -(N log(2 pi sd_d^2) + 2 beta L + N) / 2, L = sum of log r.  No prior on beta.
    (kappa, stationary sd, mu, beta) at the best beta, or None if that fit is not mean reverting."""
    n, Sa, Sb, Saa, Sbb, Sab = np.moveaxis(W, -1, 0)
    with np.errstate(all="ignore"):
        phi = (Sab - Sa * Sb / n) / (Saa - Sa * Sa / n)
        c = (Sb - phi * Sa) / n
        sd2 = (Sbb - 2 * phi * Sab - 2 * c * Sb + phi * phi * Saa + 2 * c * phi * Sa + n * c * c) / N
        ll = -0.5 * (N * np.log(2 * np.pi * sd2) + 2 * GRID * L + N)
    j = int(np.nanargmax(np.where(sd2 > 0, ll, -np.inf)))
    if not (0 < phi[j] < 1 and sd2[j] > 0):
        return None
    return -np.log(phi[j]), np.sqrt(sd2[j] / (1 - phi[j] ** 2)), c[j] / (1 - phi[j]), GRID[j]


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
        if self.method in ("mle", "mleb"):
            if self.method == "mle":
                est = mle_ar1(self.post.W[int(np.argmin(np.abs(GRID)))], self.post.N)
            else:
                est = mle_beta(self.post.W, self.post.N, self.post.L)
            if est is None or not trade_ok:
                return
            k, s, mu = est[:3]
            if self.method == "mleb":
                s = s * r ** est[3]                                  # today's band, as for each MCMC draw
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
    reason: str = ""                 # why the exit was scheduled (target, cap or stop)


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
        book.marks.append((book.day, p.fly.name, book.G[p.fly.i]["date"][p.f], -c))
    book.calls.append((book.day, m / (book.equity + (1 - f) * C), 1 - f))
    book._say(1, book.day, f"MARGIN CALL  equity ${book.equity / 1e6:.3f}M < maintenance ${m / 1e6:.3f}M"
                           f"  -> cut every position by {1 - f:.1%}")
    return paid


class Engine:
    def __init__(self, G, lo, hi, method="mcmc", cfg=None, verbose=0, progress=False):
        cfg = cfg or config()["flies"]
        self.G, self.lo, self.hi, self.cfg = G, lo, hi, cfg
        b, R, M = cfg["book"], cfg["rule"], cfg["margin"]
        self.lev, self.W, self.part, self.lot_rule = b["lev"], b["W"], b["part"], b["lots"]
        self.size, self.risk = b.get("size", "notional"), b.get("risk")
        self.keep, self.cap, self.stop = R["keep"], R["cap"], R.get("stop")
        self.slip, self.tick = cfg["cost"]["slip_ticks"], cfg["cost"]["tick"]
        self.capital = self.equity = float(b["capital"])
        self.model = M["model"]
        self.mpar = M.get(self.model, {})
        self.init_mult = self.mpar.get("init_mult", 1.0)
        self.flies = [Fly(i, g, cfg, method) for i, g in enumerate(G)]
        self.idx = [dict(zip(g["date"], range(len(g["date"])))) for g in G]
        self.gross = [(np.abs(g["y1"]) + np.abs(g["y2"])) * g["pv"] for g in G]
        self.open, self.busy, self.log, self.trades, self.calls = {}, {}, [], [], []
        self.marks = []                  # (date, fly, entry date, $): each position's P&L that day, costs included
        self.keep_draws, self.draws = set(), {}
        self.verbose, self.day, self.progress = verbose, None, progress
        self.scale, self.shown = 1.0, self.capital      # run(lev=...): the progress line shows the book x scale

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
        days = np.unique(np.concatenate([g["date"] for g in self.G]))
        for n, day in enumerate(days):
            self.step(day)
            if self.progress and (n % 10 == 0 or n == len(days) - 1):
                if day <= self.lo:
                    text = f"{str(day)[:10]}  warm-up: fitting posteriors, trading starts {str(self.lo + np.timedelta64(1, 'D'))[:10]}"
                else:
                    text = f"{str(day)[:10]}  trading: equity ${self.shown:,.0f}  open {len(self.open):2d}  trades {len(self.trades)}"
                bar(self.progress, n + 1, len(days), text)
            if day > self.hi and not self.open:
                if self.progress:
                    bar(self.progress, len(days), len(days), f"{str(day)[:10]}  done: equity ${self.shown:,.0f}, "
                                                             f"{len(self.trades)} trades")
                break
        L = pd.DataFrame(self.log, columns=["date", "equity", "pnl", "n_open", "gross", "maint"]).set_index("date")
        return L, pd.DataFrame(self.trades)

    def step(self, day):
        self.day, eq_prev = day, self.equity                  # equity at the close before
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
            self.marks.append((day, fl.name, g["date"][p.f], d))
            if p.pnl / self.equity < p.worst:
                p.worst, p.worst_day = p.pnl / self.equity, day
            if t == p.exit_at or t == fl.n - 1:
                why = ("stop" if t == p.exit_at and p.reason == "stop" else "target" if t == p.exit_at and
                       p.sig.side * (fl.x - p.sig.mu) >= 0 else "cap" if t == p.exit_at else "expiry")
                cx = p.lots * (p.sig.c / 2 * fl.pv + self.slip * 4 * self.tick[fl.tk])
                pnl -= cx
                self.marks.append((day, fl.name, g["date"][p.f], -cx))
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
            elif p.exit_at < 0 and t > p.f:
                x0 = g["y1"][p.f] - g["y2"][p.f]                         # the fly at the fill
                if p.sig.side * (x - p.sig.mu) >= 0 or (self.cap and t - p.f >= self.cap):
                    p.exit_at = t + 1
                elif self.stop and p.sig.side * (x - x0) <= -self.stop * abs(p.sig.mu - x0):
                    p.exit_at, p.reason = t + 1, "stop"                 # moved stop x the distance to target against us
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
                if self.size != "notional":
                    x = g["y1"][max(sig.t - 60, 0):sig.t + 1] - g["y2"][max(sig.t - 60, 0):sig.t + 1]
                    sd = np.std(np.diff(x), ddof=1) * fl.pv            # $ one lot moves on a typical day
                    by_risk = self.risk * eq0 / sd if sd > 0 else 0.0
                    lots = min(by_risk, room) if self.size == "risk" else min(lots, by_risk)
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
                self.marks.append((day, fl.name, g["date"][t], -lots * c1))
                self._say(1, day, f"OPEN  {'long ' if sig.side > 0 else 'short'}  {fl.name:22s} ${lots * fl.gross / 1e6:5.2f}M"
                                  f"  vote {sig.vote:.0%}  hl {sig.hl:5.1f}d  edge kept {e1 / sig.edge0:.0%}")
        # 3. each fly learns today's close and may signal for tomorrow
        for i, t in today.items():
            g, fl = self.G[i], self.flies[i]
            trade_ok = self.lo < day <= self.hi and ("listed" not in g or g["listed"][t])   # annual mode: year t's list
            fl.close(g["y1"][t], g["y2"][t], g["dte"][t + 1] if t + 1 < fl.n else None, g["ok"][t], trade_ok)
            if fl.raw is not None and (fl.name, day) in self.keep_draws:
                self.draws[(fl.name, day)] = fl.raw
        if book:
            self.shown *= 1 + self.scale * (self.equity / eq_prev - 1)  # = engine.scaled's equity, day by day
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


# --------------------------------------------------------------------------------------------- one call: run(start, end)
SETTINGS = {"capital": ("book", "capital"), "W": ("book", "W"), "part": ("book", "part"),
            "lots": ("book", "lots"), "vote": ("rule", "vote"), "k": ("rule", "k"), "keep": ("rule", "keep"),
            "cap": ("rule", "cap"), "stop": ("rule", "stop"), "delta": ("rule", "delta"), "cost": ("cost", "per_side"),
            "slip": ("cost", "slip_ticks"), "margin": ("margin", "model"), "draws": ("posterior", "draws"),
            "select": ("select", "mode"), "size": ("book", "size"), "risk": ("book", "risk")}


def bar(what, n, N, text=""):
    """One progress line, redrawn in place (on stderr, so it never mixes with the printed results)."""
    import sys
    k = int(24 * n / max(N, 1))
    sys.stderr.write(f"\r  {what:16s} [{'#' * k}{'.' * (24 - k)}] {100 * n / max(N, 1):3.0f}%  {text:75.75s}")
    if n >= N:
        sys.stderr.write("\n")
    sys.stderr.flush()


def table(out, label):
    """The results of a run as one table, one column per book."""
    rows = [("trades", "{trades:d}"), ("Sharpe", "{sharpe:.2f}"), ("return / yr", "{ret_yr:.1%}"),
            ("max drawdown", "{max_dd:.1%}"), ("avg gross leverage", "{avg_gross:.1f}x"),
            ("peak gross leverage", "{peak_gross:.1f}x"), ("peak margin used", "{peak_margin:.1%}"),
            ("margin calls", "{calls:d}"), ("t (daily mean)", "{t:.2f}"), ("HAC t (daily mean)", "{hac_t:.2f}"), ("bp / trade", "{bp_trade:.1f}"),
            ("win rate", "{win:.0%}"), ("final equity", "${final:,.0f}")]
    books = list(out)
    w = 34 + 14 * len(books)
    lines = ["", "=" * w, f"  {'RESULTS  ' + label:32s}" + "".join(f"{m.upper():>14s}" for m in books), "-" * w]
    for name, f in rows:
        lines.append(f"  {name:32s}" + "".join(f"{f.format(**out[m]['summary']):>14s}" for m in books))
    lines.append("=" * w)
    print("\n".join(lines))


def yearly_text(Y):
    """The per-year table, formatted for the terminal."""
    head = f"  {'year':>6s} {'trades':>7s} {'return':>8s} {'Sharpe':>7s} {'Sortino':>8s} {'max DD':>7s} {'Calmar':>7s}" \
           f" {'t':>6s} {'HAC t':>6s} {'win':>5s}"
    rows = [f"  {y!s:>6s} {r.trades:7.0f} {r['return']:8.1%} {r.sharpe:7.2f} {r.sortino:8.2f} {r.max_dd:7.1%}"
            f" {r.calmar:7.2f} {r.t:6.2f} {r.hac_t:6.2f} {r.win:5.0%}" for y, r in Y.iterrows()]
    return "\n".join([head] + rows[:-1] + ["  " + "-" * (len(head) - 2), rows[-1]])


def scaled(L, T, r, scale, capital, P):
    """The same book with every position multiplied by `scale` relative to equity, rebalanced daily: each daily return
    x scale, so Sharpe is unchanged and return, volatility, drawdown, leverage and margin scale.  On day t the positions
    are the book's times k_t = scale x (new equity / book equity) at the close before t, so each row of the position log
    P is x k_t, and a trade's P&L (the sum of its rows) adds up with the others to the equity change.  Lots and notional
    are x k on the entry day; the deepest open loss, a share of equity, is x scale.  Ignores lot rounding and the volume
    cap at the new size, and margin calls are not re-simulated."""
    r = r * scale
    eq = capital * (1 + r).cumprod()
    out = L.assign(equity=eq, pnl=eq.diff().fillna(eq.iloc[0] - capital),
                   gross=L.gross / L.equity * scale * eq, maint=L.maint / L.equity * scale * eq)
    k = scale * (eq / L.equity).shift().fillna(1.0)                  # k_t, set at the close before day t
    after = scale * eq.iloc[-1] / L.equity.iloc[-1]                  # for positions still open after the last day
    P = P.assign(pnl=P.pnl * k.reindex(pd.to_datetime(P.date)).fillna(after).to_numpy())
    if len(T):
        pnl = P.assign(entry=pd.to_datetime(P.entry)).groupby(["fly", "entry"]).pnl.sum()
        ke = k.reindex(pd.to_datetime(T.entry)).to_numpy()
        T = T.assign(pnl=pnl.reindex(pd.MultiIndex.from_arrays([T.fly, pd.to_datetime(T.entry)])).to_numpy(),
                     notional=T.notional * ke, lots=T.lots * ke)
        T = T.assign(bp=T.pnl / T.notional * 1e4, worst=T.worst * scale)
    return out, T, r, P


def run(start=2011, end=2017, method="both", markets=None, plot=True, save=None, verbose=0, period=None, lev=None,
        **settings):
    """Run the $ book on the fly-years expiring in [start, end] (years, 2000-2025) and print the risk report.
    method: mcmc | mle | both | mleb (post hoc: the MLE with beta).  settings: any of SETTINGS (e.g. vote=0.6, slip=1); the rest from the config.
    period: train | test | oos instead of start/end.  lev: maximum gross leverage.  The book is built at its fixed
    cap (book.lev, 10x) and every position is then multiplied by lev / 10, so Sharpe does not depend on lev.
    risk (with size risk or cap) is read at lev: 0.0013 with lev=40 is 0.13% of the 40x book's equity per trade per day.
    Returns {method: {"summary", "daily", "trades"}}."""
    import copy
    import time

    from project import paths
    from project.plotting import book_run
    cfg = copy.deepcopy(config()["flies"])
    for key, v in settings.items():
        if key not in SETTINGS:
            raise SystemExit(f"unknown setting {key!r}; choose from {', '.join(SETTINGS)}")
        sec, name = SETTINGS[key]
        cfg[sec][name] = v
    if period:
        lo, hi = cfg["periods"][period]
        label, yr0 = f"{period} {int(lo[:4]) + 1}-{hi[:4]}", int(lo[:4]) + 1
    else:
        start, end = int(start), int(end)
        if not 2000 <= start <= end <= 2025:
            raise SystemExit("years must satisfy 2000 <= start <= end <= 2025 (2026 contract years are incomplete)")
        if start <= 2017 < end:
            raise SystemExit("a run cannot span 2017 and 2018 (each side has its own fly list): end <= 2017 or start >= 2018")
        period, label = (f"{start - 1}-12-31", f"{end}-12-31"), f"{start}" if start == end else f"{start}-{end}"
        yr0 = start
    b, r = cfg["book"], cfg["rule"]
    lev = float(lev or b["lev"])
    scale = lev / b["lev"]
    if b.get("size", "notional") != "notional":
        if b["size"] not in ("risk", "cap") or not b.get("risk") or not 0 < b["risk"] < 1:
            raise SystemExit("size risk|cap needs risk, a share of equity per trade per day, e.g. --risk 0.0013")
        print(f"sizing: {b['size']}, a trade's typical daily move {'=' if b['size'] == 'risk' else '<='} "
              f"{b['risk']:.3%} of equity at {lev:g}x")
        b["risk"] /= scale                 # the same trades in the 10x book that is built and then scaled
    print(f"\nButterfly book  {label}  |  {method.upper()}  |  ${b['capital']:,.0f}, max leverage {lev:g}x, vote {r['vote']:g},"
          f" keep {r['keep']:g}, margin {cfg['margin']['model']}, +{cfg['cost']['slip_ticks']:g} tick"
          + (f"  (every position x {scale:g} of the {b['lev']:g}x book)" if scale != 1 else ""))
    if yr0 <= 2010:
        print("note: years up to 2010 are in sample: the flies were selected on 2000-10")
    if yr0 >= 2018:
        print("note: out-of-sample years: 2018-20 is the registered test, 2021-25 the second holdout "
              "(report/freeze/holdout_2021-25.md); the rule is frozen")
    from . import universe as U
    out, R, reports, t0 = {}, {}, {}, time.time()
    books = ("mcmc", "mle") if method == "both" else (method,)
    steps = len(books) + 1
    print(f"\n{steps} steps: load the data, then simulate {' and '.join(m.upper() for m in books)} day by day "
          f"(starting up to 2 years early: each fly first fits its posterior; trades only from {yr0})\n", flush=True)
    data = U.load(period, cfg, markets, lambda n, N, tk: bar(f"[1/{steps}] loading", n, N, f"{n}/{N} markets  {tk}"))
    for k, m in enumerate(books, 2):
        e = Engine(*data, method=m, cfg=cfg, verbose=verbose, progress=f"[{k}/{steps}] {m.upper()}")
        e.scale = scale
        L, T = e.run()
        P = pd.DataFrame(e.marks, columns=["date", "fly", "entry", "pnl"])
        L, R[m] = returns(L, e.capital, e.hi)
        if scale != 1:
            L, T, R[m], P = scaled(L, T, R[m], scale, e.capital, P)
        s = E.book_summary(L, T, R[m], e.calls)
        reports[m] = (L, T, e.calls)
        s["final"] = L.equity.iloc[-1]
        out[m] = {"summary": s, "daily": L, "trades": T, "yearly": E.yearly(L, T, R[m]), "calls": e.calls,
                  "positions": P}
        if save:
            T.to_csv(f"{save}_{m}_trades.csv", index=False)
            L.to_csv(f"{save}_{m}_daily.csv")
            out[m]["yearly"].to_csv(f"{save}_{m}_yearly.csv")
    for m, (L, T, calls) in reports.items():
        print(f"\n--- risk report, {m.upper()} " + "-" * 40)
        E.risk_report(L, T, calls, cfg["margin"]["model"])
        E.significance(R[m], T)
    table(out, label)
    for m, o in out.items():
        print(f"\n  {m.upper()} by year (trades counted in the year they close)")
        print(yearly_text(o["yearly"]))
    if len(R) == 2:
        d, lo, hi = E.paired_sharpe(R["mcmc"], R["mle"])
        print(f"  MCMC - MLE Sharpe {d:+.2f}, 90% CI [{lo:+.2f}, {hi:+.2f}] (paired 21-day block bootstrap)")
    print(f"  time {time.time() - t0:.0f} s")
    if plot:
        paths.ensure()
        f = paths.EXT_F / f"run_{label.split()[0]}.png" if plot is True else plot
        book_run({m: o["daily"] for m, o in out.items()}, f"{label}: max leverage {lev:g}x, vote {r['vote']:g}, "
                 f"keep {r['keep']:g}, margin {cfg['margin']['model']}, +{cfg['cost']['slip_ticks']:g} tick", f)
        print(f"  figure: {f}")
    return out


def main():
    a = argparse.ArgumentParser(description="Run the butterfly book. Unset settings come from configs/config.yaml (flies).")
    a.add_argument("--start", type=int, default=2011, help="first year (fly-years expiring from Jan 1); default 2011")
    a.add_argument("--end", type=int, default=2017, help="last year, <= 2025; default 2017")
    a.add_argument("--period", default=None, choices=("train", "test", "oos"), help="a preset period instead of the years")
    a.add_argument("--method", default="both", choices=("mcmc", "mle", "both", "mleb"))
    a.add_argument("--markets", default=None, help="comma list, e.g. LE,HE,GF (default: all selected flies)")
    for key, (sec, name) in SETTINGS.items():
        a.add_argument(f"--{key}", default=None, type=str if key in ("lots", "margin", "select", "size") else float,
                       help=f"overrides {sec}.{name}")
    a.add_argument("--lev", type=float, default=None,
                   help="maximum gross leverage (default 10): every position x lev/10, so Sharpe is unchanged")
    a.add_argument("--save", default=None, help="also write SAVE_<method>_{trades,daily}.csv")
    a.add_argument("--plot", default=None, help="figure path (default results/extension/figures/run_<years>.png)")
    a.add_argument("-v", "--verbose", type=int, default=0)
    o = vars(a.parse_args())
    settings = {k: o.pop(k) for k in SETTINGS if o[k] is not None}
    for k in ("cap", "draws", "capital"):   # whole numbers; stop stays a float
        if k in settings:
            settings[k] = int(settings[k])
    run(markets=o["markets"] and o["markets"].split(","), plot=o["plot"] or True, **{k: o[k] for k in
        ("start", "end", "method", "save", "verbose", "period", "lev")}, **settings)


if __name__ == "__main__":
    main()
