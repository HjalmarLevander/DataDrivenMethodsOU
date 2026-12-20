"""Day-by-day trading engine for the butterfly book: one posterior per fly-year, one $ book over all of them.

method  mcmc  the MCMC posterior (futures/mcmc.py): Bertram's band for each of 500 draws, trade if >= vote of them agree
        mle   the maximum-likelihood fit of the same running-vol model (beta fitted): one band, trade if |X - mu| >= k band
        mle0  plain AR(1) maximum likelihood (beta = 0): constant-volatility OU, the benchmark registered before 2018
Each fly-year only ever sees the prices pushed to it, one close at a time; the only forward information is the exchange
calendar (days to expiry, whether a next session exists).  Each close, in order:
  1. mark open positions to today's settlement; close those due today (target hit yesterday, stop, or expiry); then
     margin_step(): if equity < maintenance margin, cut every position pro rata until equity covers initial margin;
  2. fill yesterday's signals if today's edge is >= keep x the signal-day edge.  Size = W x lev x equity, cut to the
     leverage and margin room and to `part` of the thinnest leg's volume; whole lots.  Half the cost is paid now;
  3. each fly adds today's close to its posterior and, if it may trade tomorrow, signals; the target mu is frozen.
Exit: X back at mu (checked at a close, traded at the next), or the last session kept.  Exploratory, off by default:
rule.stop (exit once X moved against the trade by stop x its distance to mu) and book.size = risk (equal daily $ risk).

Run it:  python -m project.futures.engine --start 2018 --end 2025 [--method mcmc,mle] [--lev 40] [--set vote=0.6 slip=1]
   or:   from project.futures.engine import run;  run(2018, 2025, methods=("mcmc",), lev=40)
Settings not given come from configs/config.yaml (section flies).  Prints the risk report, the results and the results
by year, and saves a figure (equity, drawdown, leverage, margin) to results/extension/figures/run_<years>.png.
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
    profiled over GRID.  For a fixed beta the likelihood is a weighted AR(1) regression (weights r^(-2 beta),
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
        self.t, self.x, self.r, self.pending = -1, None, None, None

    def close(self, y1, y2, dte_next, ok, trade_ok):
        """Today's settlement.  dte_next: sessions-to-expiry of the next session (None if today is the last)."""
        self.t += 1
        x, r = y1 - y2, self.vr.push(y1 - y2)
        if self.t > 0:
            self.post.add(self.x, x, self.r)
        self.x, self.r, self.gross = x, r, (abs(y1) + abs(y2)) * self.pv
        self.pending = None
        if self.t < self.start or dte_next is None or dte_next > self.last or not ok:
            return
        c = 2 * self.cost * (abs(y1) + abs(y2))           # round-trip cost, price units
        ce = c + self.slip_c                               # what the decision uses: cost plus slippage allowance
        if self.method in ("mle", "mle0"):
            if self.method == "mle":
                est = mle_beta(self.post.W, self.post.N, self.post.L)
            else:
                est = mle_ar1(self.post.W[int(np.argmin(np.abs(GRID)))], self.post.N)
            if est is None or not trade_ok:
                return
            k, s, mu = est[:3]
            if self.method == "mle":
                s = s * r ** est[3]                                  # today's band, as for each MCMC draw
            z = (x - mu) / m_star(s, ce)
            side = -1 if z >= self.k else (1 if z <= -self.k else 0)
            if side:
                self.pending = Signal(self.t, side, mu, c, ce, side * (mu - x) - ce, 1.0, np.log(2) / k)
            return
        k, s, mu, beta = self.post.draws(self.rng)                  # one value per posterior draw
        s_today = s * r ** beta
        z = (x - mu) / m_star(s_today, ce)
        vote_short, vote_long = np.mean(z >= 1), np.mean(z <= -1)  # share of draws beyond each band
        side = -1 if vote_short >= vote_long else 1
        vote = max(vote_short, vote_long)
        if vote >= self.vote and trade_ok:
            mu_m = float(np.median(mu))
            self.pending = Signal(self.t, side, mu_m, c, ce, side * (mu_m - x) - ce, vote, np.log(2) / np.median(k))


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
    maint = sum(p.lots * maint_per_lot[i] for i, p in book.open.items())
    if not book.open or book.equity >= maint:
        return 0.0
    close_all = sum(p.lots * p.lot_cost for p in book.open.values())        # cost of closing the whole book
    initial = init_mult * maint
    # keep the share f of every position: equity - (1 - f) x close_all = f x initial
    f = min(max((book.equity - close_all) / (initial - close_all), 0.0), 1.0) if initial > close_all else 0.0
    paid = 0.0
    for p in book.open.values():
        cost = p.lots * (1 - f) * p.lot_cost
        p.lots *= f
        p.pnl -= cost
        paid += cost
        book.equity -= cost
        book.marks.append((book.day, p.fly.name, book.G[p.fly.i]["date"][p.f], -cost))
    book.calls.append((book.day, maint / (book.equity + (1 - f) * close_all), 1 - f))
    return paid


class Engine:
    def __init__(self, G, lo, hi, method="mcmc", cfg=None, progress=False):
        cfg = cfg or config()["flies"]
        self.G, self.lo, self.hi, self.cfg = G, lo, hi, cfg
        b, R, M = cfg["book"], cfg["rule"], cfg["margin"]
        self.lev, self.W, self.part, self.lot_rule = b["lev"], b["W"], b["part"], b["lots"]
        self.size, self.risk = b["size"], b["risk"]
        self.keep, self.cap, self.stop = R["keep"], R["cap"], R["stop"]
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
        self.day, self.progress = None, progress
        self.scale, self.shown = 1.0, self.capital      # run(lev=...): the progress line shows the book x scale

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
        """One session: mark the open trades and close those that are due, fill yesterday's signals, then let every
        fly see today's close (it may signal for tomorrow).  Logs the day once the period has started."""
        self.day, equity_before = day, self.equity
        today = {i: ix[day] for i, ix in enumerate(self.idx) if day in ix}      # fly index -> its row today
        trading = day > self.lo
        pnl = self.mark_and_close(day, today)
        self.equity += pnl
        if self.model != "none" and self.open:
            maint_per_lot = {i: self.maint_lot(i, today.get(i, p.f)) for i, p in self.open.items()}
            pnl -= margin_step(self, maint_per_lot, self.init_mult)
        if trading:
            pnl = self.fill(day, today, pnl)
        may_signal = self.lo < day <= self.hi                                   # no new trades after the period
        for i, t in today.items():
            g, fly = self.G[i], self.flies[i]
            dte_next = g["dte"][t + 1] if t + 1 < fly.n else None
            fly.close(g["y1"][t], g["y2"][t], dte_next, g["ok"][t], may_signal)
        if trading:
            self.shown *= 1 + self.scale * (self.equity / equity_before - 1)  # = engine.scaled's equity, day by day
            self.log.append((day, self.equity, pnl, len(self.open), self.gross_open(today), self.maint(today)))

    def mark_and_close(self, day, today):
        """Mark every open trade to today's close, close the trades due today (a scheduled exit, or the fly's last
        session) and schedule the exits for tomorrow.  Returns the day's P&L so far ($)."""
        pnl = 0.0
        for i, pos in list(self.open.items()):
            if i not in today:
                continue
            fly, g, t = pos.fly, self.G[i], today[i]
            x = g["y1"][t] - g["y2"][t]
            move = pos.sig.side * (x - fly.x) * fly.pv * pos.lots              # fly.x is still yesterday's close here
            pos.pnl += move
            pnl += move
            self.marks.append((day, fly.name, g["date"][pos.f], move))
            if pos.pnl / self.equity < pos.worst:
                pos.worst, pos.worst_day = pos.pnl / self.equity, day
            if t == pos.exit_at or t == fly.n - 1:
                pnl -= self.close_trade(day, i, pos, t)
            elif pos.exit_at < 0 and t > pos.f:
                self.schedule_exit(pos, x, t)
        return pnl

    def schedule_exit(self, pos, x, t):
        """Exit at the next close once X has reached the centre mu, or the trade has lasted `cap` sessions, or X has
        moved against the trade by `stop` times its distance to mu at the fill."""
        side, mu, g = pos.sig.side, pos.sig.mu, self.G[pos.fly.i]
        x_fill = g["y1"][pos.f] - g["y2"][pos.f]
        if side * (x - mu) >= 0 or (self.cap and t - pos.f >= self.cap):
            pos.exit_at = t + 1
        elif self.stop and side * (x - x_fill) <= -self.stop * abs(mu - x_fill):
            pos.exit_at, pos.reason = t + 1, "stop"

    @staticmethod
    def exit_reason(pos, t):
        """Why a trade closes at close t: its stop, its target (X reached mu), the time cap, or the fly's expiry."""
        if t != pos.exit_at:
            return "expiry"
        if pos.reason == "stop":
            return "stop"
        reached_mu = pos.sig.side * (pos.fly.x - pos.sig.mu) >= 0             # at the close that scheduled the exit
        return "target" if reached_mu else "cap"

    def close_trade(self, day, i, pos, t):
        """Close a trade at today's close and record it.  Returns the exit cost ($), paid from today's P&L."""
        fly, g, sig = pos.fly, self.G[i], pos.sig
        exit_cost = pos.lots * self.lot_cost(fly, sig)
        self.marks.append((day, fly.name, g["date"][pos.f], -exit_cost))
        pos.pnl -= pos.lots * sig.c * fly.pv + 2 * self.slip * 4 * self.tick[fly.tk] * pos.lots   # round trip
        del self.open[i]
        self.busy[i] = t + 1                                  # signals from before the exit are not filled
        self.trades.append({"fly": fly.name, "signal": g["date"][sig.t], "entry": g["date"][pos.f], "exit": day,
                            "side": sig.side, "x_entry": g["y1"][pos.f] - g["y2"][pos.f], "mu": sig.mu, "pv": fly.pv,
                            "vote": sig.vote, "hl": sig.hl, "notional": pos.notional,
                            "bp": pos.pnl / pos.notional * 1e4 if pos.notional else np.nan, "lots": pos.lots,
                            "hold": t - pos.f, "why": self.exit_reason(pos, t), "pnl": pos.pnl, "worst": pos.worst,
                            "worst_day": pos.worst_day, "target_lots": pos.target})
        return exit_cost

    def fill(self, day, today, pnl):
        """Fill yesterday's signals at today's close, in fly order, if enough of the edge is left and there is room
        under the leverage cap and the margin.  Returns the day's P&L after the entry costs ($)."""
        equity = self.equity                                  # every new trade is sized on the same equity
        free_notional = self.lev * self.equity - self.gross_open(today)
        free_margin = self.equity - self.init_mult * self.maint(today) if self.model != "none" else np.inf
        for fly in self.flies:
            sig = fly.pending
            if sig is None or fly.i not in today or sig.t < self.busy.get(fly.i, -1) or fly.i in self.open:
                continue
            g, t = self.G[fly.i], today[fly.i]
            x = g["y1"][t] - g["y2"][t]
            edge = sig.side * (sig.mu - x) - sig.ce           # edge left at today's close, net of the decision cost
            if not (edge > 0 and edge >= self.keep * max(sig.edge0, 0)):
                continue
            entry_cost = self.lot_cost(fly, sig)              # $ per lot
            # lots that fit under the leverage cap (gross <= lev x equity), after paying the entry cost
            notional_per_lot = fly.gross + self.lev * entry_cost
            leverage_room = max(free_notional, 0) / notional_per_lot
            # lots that fit under the margin (equity >= initial margin of the book)
            margin_room = np.inf
            if self.model != "none":
                margin_per_lot = self.init_mult * self.maint_lot(fly.i, t) + entry_cost
                margin_room = max(free_margin, 0) / margin_per_lot
            room = min(leverage_room, margin_room)
            lots, target = self.size_lots(fly, sig, g, equity, room)
            if lots <= 0 or free_notional <= 0:
                continue
            self.open[fly.i] = Position(fly, sig, lots, t, entry_cost, notional=lots * fly.gross, target=target)
            free_notional -= lots * notional_per_lot
            if self.model != "none":
                free_margin -= lots * margin_per_lot
            self.equity -= lots * entry_cost
            pnl -= lots * entry_cost
            self.marks.append((day, fly.name, g["date"][t], -lots * entry_cost))
        return pnl

    def size_lots(self, fly, sig, g, equity, room):
        """Lots for a new trade, and the target before rounding: W x lev x equity of notional (size = risk: the same
        typical daily $ move for every trade), within the room and at most `part` of the thinnest leg's volume on the
        signal day, then rounded to whole flies."""
        lots = min(self.W * self.lev * equity / fly.gross, room)
        if self.size == "risk":
            start = max(sig.t - 60, 0)
            x = g["y1"][start:sig.t + 1] - g["y2"][start:sig.t + 1]
            daily_move = np.std(np.diff(x), ddof=1) * fly.pv  # $ one lot moves on a typical day
            lots = min(self.risk * equity / daily_move if daily_move > 0 else 0.0, room)
        thinnest = np.nanmin(g["vol"][sig.t] / np.array([1, 2, 1]))   # flies the thinnest leg's volume allows
        lots = min(lots, self.part * thinnest) if np.isfinite(thinnest) else 0.0
        target = lots
        if self.lot_rule == "nearest" and lots > 0:
            n = np.floor(lots + 0.5)                          # nearest whole fly (n, -2n, n); 0.5 rounds up
            if n > 1.5 * lots:                                # never more than 1.5x the target
                n = np.floor(lots)
            lots = min(n, np.floor(min(room, self.part * thinnest)))
        return lots, target

def returns(L, capital, hi):
    """Daily book returns over the period (the wind-down after its last day is dropped)."""
    L = L[L.index <= hi].set_index(pd.to_datetime(L.index[L.index <= hi]))
    return L, L.equity.pct_change().fillna(L.equity.iloc[0] / capital - 1)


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


# --------------------------------------------------------------------------------- one call: run(start, end)
SETTINGS = {"capital": ("book", "capital"), "W": ("book", "W"), "part": ("book", "part"), "lots": ("book", "lots"),
            "size": ("book", "size"), "risk": ("book", "risk"), "vote": ("rule", "vote"), "k": ("rule", "k"),
            "keep": ("rule", "keep"), "delta": ("rule", "delta"), "cap": ("rule", "cap"), "stop": ("rule", "stop"),
            "cost": ("cost", "per_side"), "slip": ("cost", "slip_ticks"), "margin": ("margin", "model"),
            "draws": ("posterior", "draws")}
METHODS = ("mcmc", "mle", "mle0")
SUMMARY = (("trades", "{trades:d}"), ("Sharpe", "{sharpe:.2f}"), ("return / yr", "{ret_yr:.1%}"),
           ("max drawdown", "{max_dd:.1%}"), ("avg gross leverage", "{avg_gross:.1f}x"),
           ("peak margin used", "{peak_margin:.1%}"), ("margin calls", "{calls:d}"), ("HAC t (daily mean)", "{hac_t:.2f}"),
           ("bp / trade", "{bp_trade:.1f}"), ("win rate", "{win:.0%}"), ("final equity", "${final:,.0f}"))


def bar(what, n, N, text=""):
    """One progress line, redrawn in place (on stderr, so it never mixes with the printed results)."""
    import sys
    k = int(24 * n / max(N, 1))
    sys.stderr.write(f"\r  {what:16s} [{'#' * k}{'.' * (24 - k)}] {100 * n / max(N, 1):3.0f}%  {text:75.75s}")
    if n >= N:
        sys.stderr.write("\n")
    sys.stderr.flush()


def config_with(settings):
    """The flies config with the given settings (names in SETTINGS) changed."""
    import copy
    cfg = copy.deepcopy(config()["flies"])
    for key, v in settings.items():
        if key not in SETTINGS:
            raise SystemExit(f"unknown setting {key!r}; choose from {', '.join(SETTINGS)}")
        sec, name = SETTINGS[key]
        cfg[sec][name] = v
    return cfg


def run(start, end, methods=("mcmc", "mle"), lev=None, plot=True, **settings):
    """Run the books on the fly-years expiring in start..end (years, 2000-2025; a run cannot span 2017 and 2018) and
    print the risk report, the results and the results by year.  methods: any of METHODS.  settings: any of SETTINGS
    (e.g. vote=0.6, slip=1); the rest from the config.  lev: the book is built at book.lev (10x) and every position is
    then multiplied by lev / 10, so the Sharpe ratio does not depend on lev.
    Returns {method: {"summary", "daily", "trades", "positions", "calls"}}."""
    import time

    from project import paths
    from project.plotting import book_run

    from . import universe as U
    cfg = config_with(settings)
    if not 2000 <= start <= end <= 2025:
        raise SystemExit("years must satisfy 2000 <= start <= end <= 2025 (2026 contract years are incomplete)")
    b = cfg["book"]
    lev = float(lev or b["lev"])
    scale = lev / b["lev"]
    if b["size"] == "risk":
        if not b["risk"] or not 0 < b["risk"] < 1:
            raise SystemExit("size risk needs risk, a share of equity per trade per day, e.g. --set size=risk risk=0.0013")
        b["risk"] /= scale                 # read at lev: the same trades in the 10x book that is built and then scaled
    label = f"{start}" if start == end else f"{start}-{end}"
    print(f"\nButterfly book {label} | {', '.join(m.upper() for m in methods)} | ${b['capital']:,.0f}, max leverage "
          f"{lev:g}x | " + ", ".join(f"{k} {v}" for k, v in settings.items()))
    if start <= 2010:
        print("note: years up to 2010 are in sample (the flies were selected on 2000-10)")
    out, t0 = {}, time.time()
    steps = len(methods) + 1
    data = U.load(f"{start - 1}-12-31", f"{end}-12-31", cfg,
                  lambda n, N, tk: bar(f"[1/{steps}] loading", n, N, f"{n}/{N} markets  {tk}"))
    for k, m in enumerate(methods, 2):
        e = Engine(*data, method=m, cfg=cfg, progress=f"[{k}/{steps}] {m.upper()}")
        e.scale = scale
        L, T = e.run()
        P = pd.DataFrame(e.marks, columns=["date", "fly", "entry", "pnl"])
        L, r = returns(L, e.capital, e.hi)
        if scale != 1:
            L, T, r, P = scaled(L, T, r, scale, e.capital, P)
        s = E.book_summary(L, T, r, e.calls)
        s["final"] = L.equity.iloc[-1]
        out[m] = {"summary": s, "daily": L, "trades": T, "positions": P, "calls": e.calls, "returns": r}
    for m, o in out.items():
        print(f"\n--- risk report, {m.upper()} " + "-" * 40)
        E.risk_report(o["daily"], o["trades"], o["calls"], cfg["margin"]["model"])
    w = 34 + 14 * len(out)
    print("\n" + "=" * w + f"\n  {'RESULTS ' + label:32s}" + "".join(f"{m.upper():>14s}" for m in out) + "\n" + "-" * w)
    for name, f in SUMMARY:
        print(f"  {name:32s}" + "".join(f"{f.format(**o['summary']):>14s}" for o in out.values()))
    print("=" * w)
    for m, o in out.items():
        Y = E.yearly(o["daily"], o["trades"], o["returns"])
        print(f"\n  {m.upper()} by year (trades counted in the year they close)\n"
              + Y[["trades", "return", "sharpe", "max_dd", "hac_t", "win"]].to_string(float_format="{:.3f}".format))
    if "mcmc" in out:
        for m in [m for m in out if m != "mcmc"]:
            d, lo, hi = E.sharpe_difference(out[m]["returns"], out["mcmc"]["returns"])
            _, plo, phi = E.paired_sharpe(out[m]["returns"], out["mcmc"]["returns"])
            print(f"  {m.upper()} - MCMC Sharpe {d:+.2f}, 90% CI [{lo:+.2f}, {hi:+.2f}] (each book resampled), "
                  f"[{plo:+.2f}, {phi:+.2f}] (paired)")
    print(f"  time {time.time() - t0:.0f} s")
    if plot:
        paths.ensure()
        f = paths.EXT_F / f"run_{label}.png"
        book_run({m: o["daily"] for m, o in out.items()}, f"{label}: max leverage {lev:g}x", f)
        print(f"  figure: {f.relative_to(paths.ROOT)}")
    return out


def main():
    a = argparse.ArgumentParser(description="Run the butterfly book on new years or settings. Settings not given come "
                                            "from configs/config.yaml (section flies).")
    a.add_argument("--start", type=int, default=2018, help="first year (fly-years expiring from Jan 1); default 2018")
    a.add_argument("--end", type=int, default=2025, help="last year, <= 2025; default 2025")
    a.add_argument("--method", default="mcmc,mle", help=f"comma list of {', '.join(METHODS)}; default mcmc,mle")
    a.add_argument("--lev", type=float, default=None, help="max gross leverage (default 10); Sharpe does not change")
    a.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help=f"change config settings for this run: {', '.join(SETTINGS)}")
    o = a.parse_args()
    methods = tuple(o.method.split(","))
    if set(methods) - set(METHODS):
        raise SystemExit(f"--method: choose from {', '.join(METHODS)}")
    settings = {}
    for kv in o.set:
        k, _, v = kv.partition("=")
        settings[k] = None if v in ("null", "none") else v if k in ("lots", "margin", "size") else float(v)
        if k in ("cap", "draws", "capital") and settings[k] is not None:
            settings[k] = int(settings[k])
    run(o.start, o.end, methods, o.lev, **settings)


if __name__ == "__main__":
    main()
