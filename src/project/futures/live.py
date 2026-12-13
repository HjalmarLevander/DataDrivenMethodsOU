"""Day-by-day trading engine for the butterfly strategy: a $ book over many flies, one MCMC posterior per fly
(or, with method="mle", the same rule on the single AR(1) MLE: the band at the point estimate, all-or-nothing vote).

Each fly (one contract year of one butterfly) only ever sees the prices pushed to it, one close at a time; the only
forward information is the exchange calendar (days to expiry, whether a next session exists).  Each close, in order:
  1. book: mark open positions to today's settlement; close those due today (target hit yesterday, cap, or expiry);
  2. book: fill yesterday's signals if today's edge is >= KEEP x the signal-day edge.  Size = min(W x LEV x equity,
     free notional = LEV x equity - open gross), cut to PART of the thinnest leg's 20-day median volume; half the
     round-trip cost paid now, half at the exit;
  3. each fly: add today's close to its posterior (running-vol MCMC, chains kept through the contract year), and if it
     may trade tomorrow, take Bertram's band per draw (cost + DELTA ticks of slippage per contract per side) and signal
     if >= VOTE of the draws put X beyond it.  The target mu (median draw) is frozen at the signal.
Exit: X back at mu (checked at a close, traded at the next), CAP sessions (None = no cap), or the last session kept.
Periods: train 2000-10, test 2011-17 (flies selected on 2000-10); oos 2018-20 is locked (OOS_CONFIRM=yes, frozen spec).
Usage: python -m project.futures.live --period test --method both --lev 10 -v 1 --plot"""
import argparse
import copy
from dataclasses import dataclass

import numpy as np
import pandas as pd
from futspread.instances import build_instance, instance_legs
from futspread.universe import POINT_VALUE

from project.models import m_star

from . import universe as U
from .sampler import GRID, VolMH, VolRatio, vsums

COST, ND, START, LAST, PRIOR_N = 2.5e-4, 500, 20, -41, 250
TICK = dict(CL=10, NG=10, HO=4.2, RB=4.2, GC=10, SI=25, HG=12.5, ZC=12.5, ZW=12.5, ZS=12.5, ZL=6, ZM=10, ZO=12.5, KE=12.5,
            SB=11.2, KC=18.75, CC=10, CT=5, OJ=7.5, LE=10, HE=10, GF=12.5, BRN=10, G=25, DC=20, **{"6C": 5.0})
SPAN_Q, SPAN_H, SPAN_WIN, SPAN_INIT = 0.99, 2, 250, 1.1   # exchange-style margin: 99% 2-session move; initial = 1.1 x maint.
PERIODS = {"train": ("1999-12-31", "2010-12-31"), "test": ("2010-12-31", "2017-12-31"), "oos": ("2017-12-31", "2020-12-31")}


# ---------------------------------------------------------------- data: one dict per fly-year, prior from earlier years
def load(period, markets=None, selection=None):
    lo, hi = (np.datetime64(d) for d in PERIODS[period])
    if period == "oos":
        U.open_oos(PERIODS["oos"][1])                                  # refuses unless OOS_CONFIRM=yes
    span = {"train": (None, U.SPLIT), "test": (U.SPLIT, U.CUT), "oos": (U.CUT, U.DATA_END)}[period]
    first, last = (None if d is None else np.datetime64(d) for d in span)
    if selection:                                                      # "FILE:COLUMN" (a boolean column)
        f, col = selection.rsplit(":", 1)
        sel = pd.read_csv(f)
        sel = sel[sel[col].astype(bool)]
    else:
        sel = pd.read_csv("results/stage2/selection.csv").query("selected")
    out = []
    for tk, q in sel.groupby("ticker"):
        if markets and tk not in markets:
            continue
        info, px, pv = U.contracts(tk), U.prices(tk), POINT_VALUE[tk]
        for spec in U.flies(tk, U.liquid(info, px)):
            if spec.code not in set(q.fly):
                continue
            allin = U.instances(spec, info, px)
            seed = int(np.random.default_rng(U.seed(spec.code, 0, 3)).integers(2 ** 63))
            for g in allin:
                earlier = [e for e in allin if e["date"][-1] < g["date"][0]]
                end = g["date"][-1]                                    # a fly-year belongs to the period it expires in
                if not earlier or (first is not None and end <= first) or end > last:
                    continue
                parts = [vsums(e["y1"] - e["y2"]) for e in earlier]
                W, N, L = (sum(p[i] for p in parts) for i in range(3))
                f = min(1.0, PRIOR_N / N)
                out.append(dict(g, fly=spec.code, tk=tk, pv=pv, prior=(W * f, N * f, L * f), seed=seed,
                                vol=_legs_volume(spec, info, px, g), scan=_scan(earlier, g)))
    last_day = max(g["date"][-1] for g in out)
    assert period == "oos" or last_day <= np.datetime64("2017-12-31"), f"data after 2017 was loaded ({last_day}): 2018+ is out of sample"
    return out, lo, hi


def _legs_volume(spec, info, px, g):
    """20-session median volume of each leg (causal), on the fly-year's dates."""
    d = build_instance(spec, instance_legs(info, spec, g["year"]), px, lookback_years=2)
    d = d[d.td_to_ltd <= -2]
    v = d[[f"l{i}_volume" for i in (1, 2, 3)]].astype(float).fillna(0).rolling(U.WIN).median()
    v.index = pd.DatetimeIndex(d.date)
    return v.reindex(pd.DatetimeIndex(g["date"])).to_numpy()


def _scan(earlier, g, h=SPAN_H, q=SPAN_Q, win=SPAN_WIN):
    """SPAN-like scanning range of the fly (price units, per lot), causal: the q-quantile of |X_t - X_(t-h)| over the
    last `win` h-session moves known at each close, continuing from the two previous contract years."""
    def mv(e):
        x = e["y1"] - e["y2"]
        return np.abs(x[h:] - x[:-h])
    prev = [mv(e) for e in sorted(earlier, key=lambda e: e["date"][-1])[-2:]]
    cur = np.r_[np.full(h, np.nan), mv(g)]
    s = pd.Series(np.r_[np.concatenate(prev) if prev else [], cur]).rolling(win, min_periods=50).quantile(q)
    return s.to_numpy()[-len(cur):]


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


# ---------------------------------------------------------------- one fly-year: sees one close at a time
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
    def __init__(self, i, g, delta, method="mcmc", k=1.0, record=False):
        self.i, self.name = i, f"{g['fly']}'{str(g['year'])[2:]}"
        self.pv, self.tk, self.n = g["pv"], g["tk"], len(g["date"])
        W, N, L = (p.copy() if isinstance(p, np.ndarray) else p for p in g["prior"])
        j0 = int(np.argmin(np.abs(GRID)))
        m = W[j0, 2] / W[j0, 0]
        self.post = VolMH((m, np.sqrt(max(W[j0, 4] / W[j0, 0] - m * m, 1e-12))), W, N, L)
        self.rng, self.vr = np.random.default_rng([g["seed"], g["year"]]), VolRatio()
        self.slip_c = 2 * delta * 4 * TICK[g["tk"]] / g["pv"]
        self.t, self.x, self.r = -1, None, None
        self.pending, self.method, self.k, self.record, self.rec = None, method, k, record, None

    def close(self, y1, y2, dte_next, ok, vote, trade_ok):
        """Today's settlement.  dte_next: sessions-to-expiry of the next session (None if today is the last)."""
        self.t += 1
        x, r = y1 - y2, self.vr.push(y1 - y2)
        if self.t > 0:
            self.post.add(self.x, x, self.r)
        self.x, self.r, self.gross = x, r, (abs(y1) + abs(y2)) * self.pv
        self.pending, self.rec, self.trk = None, None, None
        if self.t < START or dte_next is None or dte_next > LAST or not ok:
            if getattr(self, "track_today", False) and self.t > 0:
                post = copy.deepcopy(self.post)                    # a copy: the real chains and stream are untouched
                k_, _, mu_, _ = post.draws(self.track_rng)
                self.trk = self._track(x, k_, mu_)
            return
        c = 2 * COST * (abs(y1) + abs(y2))
        if self.method == "mle":
            est = mle_ar1(self.post.W[int(np.argmin(np.abs(GRID)))], self.post.N)
            if est is None or not trade_ok:
                return
            k, s, mu = est
            ce = c + self.slip_c
            z = (x - mu) / m_star(s, ce)
            side = -1 if z >= self.k else (1 if z <= -self.k else 0)
            if side:
                self.pending = Signal(self.t, side, mu, c, ce, side * (mu - x) - ce, 1.0, np.log(2) / k)
            return
        k, s, mu, beta = self.post.draws(self.rng)
        st, ce = s * r ** beta, c + self.slip_c
        z = (x - mu) / m_star(st, ce)
        vs, vl = np.mean(z >= 1), np.mean(z <= -1)
        if getattr(self, "track_today", False):
            self.trk = self._track(x, k, mu)
        if self.record:
            self.rec = self._summary(x, r, c, ce, k, st, mu, vs, vl, dte_next)
        side = -1 if vs >= vl else 1
        if max(vs, vl) >= vote and trade_ok:
            mu_m = float(np.median(mu))
            self.pending = Signal(self.t, side, mu_m, c, ce, side * (mu_m - x) - ce, max(vs, vl), np.log(2) / np.median(k))

    def _summary(self, x, r, c, ce, k, st, mu, vs, vl, dte_next):
        """Per-decision-day posterior and MLE summaries (read only: nothing here feeds a decision)."""
        self.raw = (k.copy(), st.copy(), mu.copy())
        hl = np.log(2) / k
        est = mle_ar1(self.post.W[int(np.argmin(np.abs(GRID)))], self.post.N)
        mk, ms, mm = est if est is not None else (np.nan,) * 3
        return dict(t=self.t, dte_next=dte_next, x=x, c=c, ce=ce, N=self.post.N, r=r, vote_s=vs, vote_l=vl,
                    k_med=np.median(k), k_sd=k.std(), hl_med=np.median(hl), hl_q05=np.quantile(hl, .05),
                    hl_q95=np.quantile(hl, .95), p_slow=np.mean(hl > 20), mu_med=np.median(mu), mu_sd=mu.std(),
                    s_med=np.median(st), band=m_star(np.median(st), ce), mle_k=mk, mle_mu=mm, mle_s=ms,
                    mle_z=(x - mm) / m_star(ms, ce) if est is not None else np.nan, **self._extra(x, ce, k, st, mu, mk, mm))

    def _extra(self, x, ce, k, st, mu, mk, mm):
        """Part C features (read only): band dispersion and posterior predictive vs MLE plug-in moves at h = 1, 5, 10, 20."""
        ms_ = m_star(st, ce)
        side = np.sign(x - mm) if np.isfinite(mm) else np.sign(x - np.median(mu))
        out = dict(U=ms_.std() / ms_.mean(), unc_sig=(mu + side * ms_).std() / abs(x - mm) if np.isfinite(mm) and x != mm else np.nan)
        for h in (1, 5, 10, 20):
            mv = (mu - x) * (1 - np.exp(-k * h))
            sd = np.sqrt(mv.var() + np.mean(st ** 2 * (1 - np.exp(-2 * k * h))))
            out.update({f"pp_move{h}": mv.mean(), f"pp_sd{h}": sd,
                        f"mle_move{h}": (mm - x) * (1 - np.exp(-mk * h)) if np.isfinite(mk) else np.nan})
        return out

    @staticmethod
    def _track(x, k, mu):
        """Open-trade tracking (read only): P(mu_j < x) (a long's wrong-sign share for any horizon), P(half-life > 60)."""
        return dict(p_mu_below=float(np.mean(mu < x)), p_hl60=float(np.mean(np.log(2) / k > 60)))

    def edge(self, sig):
        return sig.side * (sig.mu - self.x) - sig.ce


@dataclass
class Position:
    fly: Fly
    sig: Signal
    lots: float
    f: int
    exit_at: int = -1
    pnl: float = 0.0
    notional: float = 0.0            # gross notional at the fill
    worst: float = 0.0               # deepest mark-to-market loss of the trade, as a share of book equity
    worst_day: object = None


# ---------------------------------------------------------------- the book
class Engine:
    def __init__(self, period="test", lev=10.0, W=0.05, part=0.10, vote=0.5, keep=0.8, delta=0.5, cap=None, slip=0.0,
                 margin=None, capital=1e6, markets=None, verbose=1, plot=False, method="mcmc", k=1.0, record=False, selection=None, lots="fractional",
                 span=None):
        self.G, self.lo, self.hi = load(period, markets, selection)
        self.lev, self.W, self.part, self.vote, self.keep, self.cap, self.slip = lev, W, part, vote, keep, cap, slip
        self.capital = self.equity = capital
        self.lot_rule = lots                                  # 'fractional' or 'nearest' (whole flies, fixed at entry)
        self.margin, self.calls = margin, []                   # maintenance margin per $ of gross notional
        self.span = span                                       # exchange-style margin: span x scanning range per lot
        self.flies = [Fly(i, g, delta, method, k, record) for i, g in enumerate(self.G)]
        self.recs = [] if record else None
        self.draw_keys, self.draws_out, self.track_keys, self.tracks = set(), {}, set(), {}
        self.idx = [dict(zip(g["date"], range(len(g["date"])))) for g in self.G]
        self.gross = [(np.abs(g["y1"]) + np.abs(g["y2"])) * g["pv"] for g in self.G]
        self.open, self.busy, self.log, self.trades = {}, {}, [], []
        self.verbose, self.plot = verbose, plot and _Plot(lev, margin)
        if margin and lev * margin > 1:
            print(f"note: --lev {lev:g} needs {lev * margin:.0%} of equity as margin; new trades stop at {1 / margin:.1f}x")

    def gross_open(self, today):
        """Open gross notional at today's prices (a fly with no quote today: at its fill-day price)."""
        return sum(p.lots * self.gross[i][today.get(i, p.f)] for i, p in self.open.items())

    def scan(self, i, t):
        """Exchange-style maintenance margin per lot ($): span x the fly's scanning range known at close t."""
        s = self.G[i]["scan"][t]
        return self.span * self.G[i]["pv"] * (s if np.isfinite(s) else np.nanmax(self.G[i]["scan"][:t + 1], initial=0))

    def maint(self, today):
        """Exchange-style maintenance margin of the open book ($)."""
        return sum(p.lots * self.scan(i, today.get(i, p.f)) for i, p in self.open.items())

    @staticmethod
    def lot_cost(fl, sig, slip):
        """Cost of opening or closing one lot ($): half the round-trip cost plus slippage on the four contracts."""
        return sig.c / 2 * fl.pv + slip * 4 * TICK[fl.tk]

    def run(self):
        days = np.unique(np.concatenate([g["date"] for g in self.G]))
        for day in days:
            self.step(day)
            if day > self.hi and not self.open:
                break
        if self.plot:
            self.plot.done()
        L = pd.DataFrame(self.log, columns=["date", "equity", "pnl", "n_open", "gross", "maint"]).set_index("date")
        return L, pd.DataFrame(self.trades)

    def step(self, day):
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
                cost = p.lots * (p.sig.c / 2 * fl.pv + self.slip * 4 * TICK[fl.tk])
                pnl -= cost
                p.pnl -= p.lots * p.sig.c * fl.pv + 2 * self.slip * 4 * TICK[fl.tk] * p.lots
                del self.open[i]
                self.busy[i] = t + 1
                self.trades.append(dict(fly=fl.name, signal=self.G[i]["date"][p.sig.t], entry=self.G[i]["date"][p.f], exit=day,
                                        side=p.sig.side, x_entry=g["y1"][p.f] - g["y2"][p.f], mu=p.sig.mu, pv=fl.pv,
                                        vote=p.sig.vote, hl=p.sig.hl, notional=p.notional,
                                        bp=p.pnl / p.notional * 1e4 if p.notional else np.nan, lots=p.lots,
                                        hold=t - p.f, why=why, pnl=p.pnl, worst=p.worst, worst_day=p.worst_day,
                                        target_lots=getattr(p, "target", p.lots)))
                self._say(1, day, f"EXIT  {why:6s} {fl.name:22s} held {t - p.f:3d}d  P&L {p.pnl:+10,.0f}")
            elif p.exit_at < 0 and t > p.f and (p.sig.side * (x - p.sig.mu) >= 0 or (self.cap and t - p.f >= self.cap)):
                p.exit_at = t + 1
        self.equity += pnl
        # 1b. margin call: equity below maintenance margin -> cut every position pro rata back to the limit
        if self.margin and self.open:
            gross = self.gross_open(today)
            if self.equity < self.margin * gross:
                f = max(self.equity, 0) / (self.margin * gross)
                for i, p in self.open.items():
                    cut = p.lots * (1 - f)
                    c = cut * (p.sig.c / 2 * p.fly.pv + self.slip * 4 * TICK[p.fly.tk])
                    p.lots -= cut
                    p.pnl -= c
                    pnl -= c
                    self.equity -= c
                self.calls.append((day, gross / (self.equity + 1e-9), 1 - f))
                self._say(1, day, f"MARGIN CALL  equity ${self.equity / 1e6:.3f}M < {self.margin:.1%} x gross ${gross / 1e6:.1f}M"
                                  f"  -> cut every position by {1 - f:.1%}")
        # 1c. exchange-style margin call: equity below maintenance -> cut pro rata until equity covers INITIAL margin
        if self.span and self.open:
            m = self.maint(today)
            if self.equity < m:
                C = sum(p.lots * self.lot_cost(p.fly, p.sig, self.slip) for p in self.open.values())
                I = SPAN_INIT * m                                  # keep f: E - (1-f) C = f x initial
                f = min(max((self.equity - C) / (I - C), 0.0), 1.0) if I > C else 0.0
                for p in self.open.values():
                    c = p.lots * (1 - f) * self.lot_cost(p.fly, p.sig, self.slip)
                    p.lots *= f
                    p.pnl -= c
                    pnl -= c
                    self.equity -= c
                self.calls.append((day, m / (self.equity + (1 - f) * C), 1 - f))
                self._say(1, day, f"MARGIN CALL  equity ${self.equity / 1e6:.3f}M < maintenance ${m / 1e6:.3f}M"
                                  f"  -> cut every position by {1 - f:.1%}")
        # 2. fill yesterday's signals
        if book:
            cap = min(self.lev, 1 / self.margin) if self.margin else self.lev
            eq0, free = self.equity, cap * self.equity - self.gross_open(today)
            mfree = self.equity - SPAN_INIT * self.maint(today) if self.span else np.inf   # equity not tied up as initial margin
            for fl in self.flies:
                sig = fl.pending
                if sig is None or fl.i not in today or sig.t < self.busy.get(fl.i, -1) or fl.i in self.open:
                    continue
                g, t = self.G[fl.i], today[fl.i]
                x = g["y1"][t] - g["y2"][t]
                e1 = sig.side * (sig.mu - x) - sig.ce
                if not (e1 > 0 and e1 >= self.keep * max(sig.edge0, 0)):
                    self._say(2, day, f"skip  keep   {fl.name:22s} edge {e1 / sig.edge0:4.0%} of signal day")
                    continue
                want = self.W * self.lev * eq0
                capv = np.nanmin(g["vol"][sig.t] / np.array([1, 2, 1]))
                c1 = self.lot_cost(fl, sig, self.slip)
                # room per lot: gross must stay <= cap x equity AFTER paying the entry cost, i.e. each lot uses
                # gross + cap x cost of the leverage room (and initial margin + cost of the margin room)
                room = min(max(free, 0) / (fl.gross + cap * c1),
                           max(mfree, 0) / (SPAN_INIT * self.scan(fl.i, t) + c1) if self.span else np.inf)
                lots = min(want / fl.gross, room)
                lots = min(lots, self.part * capv) if np.isfinite(capv) else 0.0
                target = lots
                if self.lot_rule == "nearest" and lots > 0:
                    n = np.floor(lots + 0.5)                     # nearest whole fly (n, -2n, n); 0.5 rounds up
                    if n > 1.5 * lots:                           # risk cap: never more than 1.5x the target
                        n = np.floor(lots)
                    hard = np.floor(min(room, self.part * capv))
                    lots = min(n, hard)                          # leverage room, margin room, volume cap stay hard limits
                if lots <= 0 or free <= 0:
                    self._say(2, day, f"skip  room   {fl.name:22s} free ${max(free, 0) / 1e6:.2f}M")
                    continue
                self.open[fl.i] = Position(fl, sig, lots, t, notional=lots * fl.gross)
                self.open[fl.i].target = target
                free -= lots * (fl.gross + cap * c1)
                if self.span:
                    mfree -= lots * (SPAN_INIT * self.scan(fl.i, t) + c1)
                cost = lots * c1
                self.equity -= cost
                pnl -= cost
                self._say(1, day, f"OPEN  {'long ' if sig.side > 0 else 'short'}  {fl.name:22s} ${lots * fl.gross / 1e6:5.2f}M"
                                  f"{' (cut)' if lots * fl.gross < want * .999 else '      '}  vote {sig.vote:.0%}  "
                                  f"hl {sig.hl:5.1f}d  edge kept {e1 / sig.edge0:.0%}")
        # 3. each fly learns today's close and may signal for tomorrow
        for i, t in today.items():
            g, fl = self.G[i], self.flies[i]
            nxt = g["dte"][t + 1] if t + 1 < fl.n else None
            if self.track_keys:
                fl.track_today = (fl.name, day) in self.track_keys
                if not hasattr(fl, "track_rng"):
                    fl.track_rng = np.random.default_rng([g["seed"], g["year"], 99])
            fl.close(g["y1"][t], g["y2"][t], nxt, g["ok"][t], self.vote, self.lo < day <= self.hi)
            if fl.trk is not None:
                self.tracks[(fl.name, day)] = fl.trk
            if fl.rec is not None and (fl.name, day) in self.draw_keys:
                self.draws_out[(fl.name, day)] = fl.raw
            if fl.rec is not None:
                self.recs.append(dict(date=day, fly=fl.name, tk=fl.tk, signal=fl.pending is not None, **fl.rec))
            if fl.pending and i not in self.open:
                self._say(2, day, f"sig   {'long ' if fl.pending.side > 0 else 'short'}  {fl.name:22s} vote {fl.pending.vote:.0%}")
        if book:
            self.log.append((day, self.equity, pnl, len(self.open), self.gross_open(today), self.maint(today) if self.span else np.nan))
            self._month(day)

    def _say(self, level, day, msg):
        if self.verbose >= level:
            print(f"{str(day)[:10]}  {msg}")

    def _month(self, day):
        L = self.log
        if self.plot and len(L) % 5 == 0:
            self.plot.update(L)
        if len(L) < 2 or str(L[-2][0])[:7] == str(day)[:7] or not self.verbose:
            return
        d, eq, _, n, gross, _ = L[-2]
        done = [x for x in self.trades if str(x["exit"])[:7] == str(d)[:7]]
        win = f"  win {np.mean([x['pnl'] > 0 for x in done]):.0%}" if done else ""
        print(f"---- {str(d)[:7]}  equity ${eq / 1e6:6.3f}M ({eq / self.capital - 1:+.1%})  open {n:2d}  "
              f"gross {gross / eq:5.1f}x of {self.lev:g}x  closed {len(done):2d}{win}")


class _Plot:
    """Live chart: equity and drawdown on a date axis; leverage in use (gross / equity) in the title."""

    def __init__(self, lev, margin=None):
        import matplotlib.dates as mdates
        import matplotlib.pyplot as plt
        self.plt, self.mdates, self.lev, self.margin = plt, mdates, lev, margin
        plt.ion()
        self.fig, (self.a1, self.a2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True, height_ratios=(2, 1))
        (self.l1,) = self.a1.plot([], [], color="#C2571A", lw=2)
        (self.l2,) = self.a2.plot([], [], color="#B23A3A", lw=1.5)
        self.a1.set(ylabel="equity ($M)")
        self.a2.set(ylabel="drawdown (%)")
        for a in (self.a1, self.a2):
            a.grid(alpha=.3)
            a.xaxis.set_major_locator(mdates.YearLocator())
            a.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    def update(self, L):
        d = self.mdates.date2num(pd.to_datetime([r[0] for r in L]))
        eq = np.array([r[1] for r in L])
        dd = 100 * (eq / np.maximum.accumulate(eq) - 1)
        self.l1.set_data(d, eq / 1e6)
        self.l2.set_data(d, dd)
        self.a1.set_title(f"equity ${eq[-1] / 1e6:.3f}M   drawdown {dd[-1]:.1f}% (max {dd.min():.1f}%)   "
                          f"leverage in use {L[-1][4] / eq[-1]:.1f}x of {self.lev:g}x"
                          + (f"   margin used {self.margin * L[-1][4] / eq[-1]:.0%}" if self.margin else ""))
        for a in (self.a1, self.a2):
            a.relim()
            a.autoscale_view()
        self.a2.set_ylim(min(dd.min() * 1.1, -1), 0.5)
        self.plt.pause(0.001)

    def done(self):
        self.plt.ioff()
        self.plt.show()


def risk_report(L, T, calls=(), margin=None, span=None):
    """Drawdown, worst day, worst single trade, and the leverage at which this path would have failed.
    Return per $ of notional r_t = P&L_t / max(gross_(t-1), gross_t) is leverage-free; d* = its worst drawdown (summed).
    At a constant leverage L equity falls ~ L d*: wiped out at L = 1/d*, margin-called (maintenance m) at 1/(d* + m)."""
    eq, lev = L.equity, L.gross / L.equity
    r = eq.pct_change().fillna(eq.iloc[0] / 1e6 - 1)
    dd = eq / eq.cummax() - 1
    trough = dd.idxmin()
    peak = eq[:trough].idxmax()
    rec = eq[trough:][eq[trough:] >= eq[peak]]
    print(f"max drawdown   {-dd.min():6.1%}   peak {peak:%Y-%m-%d} -> trough {trough:%Y-%m-%d} -> "
          + (f"recovered {rec.index[0]:%Y-%m-%d}" if len(rec) else "not recovered"))
    print(f"worst day      {r.min():+6.2%}   {r.idxmin():%Y-%m-%d}")
    print(f"peak leverage  {lev.max():6.1f}x  {lev.idxmax():%Y-%m-%d}  (average {lev.mean():.1f}x)")
    print(f"               -> any maintenance margin above {1 / lev.max():.1%} of notional would have been called that day")
    g0 = np.maximum(L.gross.shift().fillna(0), L.gross)                 # a day that opens from flat: today's notional
    rn = (L.pnl / g0).where(g0 > 0, 0.0)
    u = rn.cumsum()
    dstar = -(u - u.cummax()).min()
    t2 = (u - u.cummax()).idxmin()
    print(f"per $ notional worst drawdown d* = {dstar:.2%} (trough {t2:%Y-%m-%d}), worst day {rn.min():+.2%}")
    print("breaking leverage (gross / equity) on this path:   " + "   ".join(
        f"{'wiped out' if m == 0 else f'margin {m:.0%}'}: {1 / (dstar + m):.0f}x" for m in (0, .02, .05, .10)))
    if len(T):
        w = T.nsmallest(3, "worst")
        print("worst single trades (deepest open loss, % of equity):" + "".join(
            f"\n               {x.fly:22s} {x.worst:+6.2%}  {pd.Timestamp(x.worst_day):%Y-%m-%d}  closed {x.pnl:+10,.0f} ({x.why})"
            for x in w.itertuples()))
    if margin:
        print(f"margin {margin:.1%}:  {len(calls)} margin call(s); closest: margin used {margin * lev.max():.0%} of equity"
              + "".join(f"\n               {pd.Timestamp(d):%Y-%m-%d}  cut {c:.1%}" for d, _, c in calls[:10]))
    if span:
        u = L.maint / L.equity
        print(f"exchange-style margin (x{span:g} of the 99% 2-session move; initial {SPAN_INIT:g} x maintenance): "
              f"margin used peak {u.max():.2%} of equity ({u.idxmax():%Y-%m-%d}), average {u.mean():.2%}, "
              f"days above 50% / 80%: {(u > .5).sum()} / {(u > .8).sum()}")
        print(f"margin calls   {len(calls)}" + "".join(f"\n               {pd.Timestamp(d):%Y-%m-%d}  cut {c:.1%}" for d, _, c in calls[:10]))

def significance(r, T):
    """Book: plain and HAC t of the mean daily return; trades: t of the mean P&L per trade (bp) and the win rate."""
    t_plain = r.mean() / r.std() * np.sqrt(len(r))
    print(f"t-stats        daily mean return: t {t_plain:.2f} plain, {_hac(r.to_numpy()):.2f} HAC(21)", end="")
    if len(T):
        b = T.bp.dropna()
        w = (T.pnl > 0).mean()
        print(f" | per trade {b.mean():.1f} bp, t {b.mean() / b.std() * np.sqrt(len(b)):.2f}, win {w:.0%} "
              f"(z {(w - .5) / np.sqrt(.25 / len(T)):.1f} vs 50%)")
    else:
        print()


def _hac(x, lags=21):
    """t of the mean of x with Newey-West (Bartlett) standard errors."""
    x = np.asarray(x, float)
    e = x - x.mean()
    n = len(x)
    v = e @ e / n + 2 * sum((1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n for k in range(1, lags + 1))
    return float(x.mean() / np.sqrt(v / n))


def log_trial(method, o, sr, trades, years, path="experiments/allocation/trial_log.csv"):
    """Append every run to the trial log (the trial count for the deflated Sharpe)."""
    import datetime
    import os
    row = dict(timestamp=datetime.datetime.now().isoformat(timespec="seconds"), method=method, period=o.period,
               params=f"lots={o.lots} selection={o.selection} vote={o.vote if method == 'mcmc' else '-'} k={o.k if method == 'mle' else '-'} lev={o.lev:g} W={o.W:g} "
                      f"delta={o.delta:g} cap={o.cap} margin={o.margin} span={o.span} markets={o.markets}",
               sharpe=round(float(sr), 4), trades=trades, trades_per_yr=round(trades / years, 1), note=o.note)
    pd.DataFrame([row]).to_csv(path, mode="a", header=not os.path.exists(path), index=False)


def main():
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("--period", default="test", choices=PERIODS)
    a.add_argument("--lev", type=float, default=10.0, help="max gross notional / equity")
    a.add_argument("--W", type=float, default=0.05, help="target notional per trade, share of the max book")
    a.add_argument("--vote", type=float, default=0.5, help="share of posterior draws that must agree (MCMC only)")
    a.add_argument("--k", type=float, default=1.0, help="MLE entry: |X - mu| >= k x Bertram band (MLE only)")
    a.add_argument("--delta", type=float, default=0.5, help="slippage allowance in the band (ticks/contract/side)")
    a.add_argument("--cap", type=int, default=None, help="max sessions in a trade (default: none)")
    a.add_argument("--margin", type=float, default=None, help="maintenance margin per $ of gross notional, e.g. 0.03")
    a.add_argument("--span", type=float, default=None, help="exchange-style margin: SPAN x the 99%% 2-session move per lot (1 = like the exchange)")
    a.add_argument("--markets", default=None, help="comma list, e.g. LE,HE,GF (default: all selected)")
    a.add_argument("-v", "--verbose", type=int, default=1)
    a.add_argument("--plot", action="store_true")
    a.add_argument("--method", default="mcmc", choices=("mcmc", "mle", "both"))
    a.add_argument("--record", default=None, help="MCMC: save per-decision-day posterior + MLE summaries to RECORD.pkl")
    a.add_argument("--draw-keys", default=None, help="CSV with fly,date: save the raw posterior draws on those days (needs --record)")
    a.add_argument("--track-keys", default=None, help="CSV with fly,date: read-only posterior tracking on those days (open trades)")
    a.add_argument("--selection", default=None, help="alternative fly list FILE:COLUMN (default: results/stage2/selection.csv)")
    a.add_argument("--lots", default="fractional", choices=("fractional", "nearest"), help="position size: fractional or whole flies (round to nearest, 1.5x risk cap)")
    a.add_argument("--note", default="", help="note written to the trial log")
    a.add_argument("--save", default=None, help="write each book's trades and daily log to SAVE_<method>_{trades,daily}.csv")
    o = a.parse_args()
    R = {}
    for m in (("mcmc", "mle") if o.method == "both" else (o.method,)):
        E = Engine(o.period, o.lev, o.W, vote=o.vote, k=o.k, delta=o.delta, cap=o.cap, margin=o.margin, span=o.span, markets=o.markets and o.markets.split(","),
                   verbose=o.verbose, plot=o.plot, method=m, record=bool(o.record) and m == "mcmc", selection=o.selection, lots=o.lots)
        if o.track_keys:
            K = pd.read_csv(o.track_keys, parse_dates=["date"])
            E.track_keys = {(f, np.datetime64(d, "ns")) for f, d in zip(K.fly, K.date)}
        if o.draw_keys:
            K = pd.read_csv(o.draw_keys, parse_dates=["date"])
            E.draw_keys = {(f, np.datetime64(d, "ns")) for f, d in zip(K.fly, K.date)}
        L, T = E.run()
        if o.record and E.recs is not None:
            pd.DataFrame(E.recs).to_pickle(f"{o.record}.pkl")
            if E.tracks:
                pd.Series(E.tracks).apply(pd.Series).to_pickle(f"{o.record}_tracks.pkl")
            if E.draws_out:
                pd.to_pickle(E.draws_out, f"{o.record}_draws.pkl")
        if o.save:
            T.to_csv(f"{o.save}_{m}_trades.csv", index=False)
            L.to_csv(f"{o.save}_{m}_daily.csv")
        L = L[L.index <= E.hi].set_index(pd.to_datetime(L.index[L.index <= E.hi]))
        r = L.equity.pct_change().fillna(L.equity.iloc[0] / E.capital - 1)
        R[m] = r
        print(f"\n=== {m.upper()}  {o.period}: {len(T)} trades, Sharpe {sharpe(r):.2f}, "
              f"{(L.equity.iloc[-1] / E.capital) ** (252 / len(L)) - 1:.1%}/yr, max DD {-(L.equity / L.equity.cummax() - 1).min():.0%}, "
              f"avg gross {(L.gross / L.equity).mean():.1f}x")
        risk_report(L, T, E.calls, o.margin, o.span)
        significance(r, T)
        log_trial(m, o, sharpe(r), len(T), len(L) / 252)
    if len(R) == 2:
        d, lo, hi = paired_sharpe(R["mcmc"], R["mle"])
        i = R["mcmc"].index.intersection(R["mle"].index)
        dd = (R["mcmc"].reindex(i) - R["mle"].reindex(i)).to_numpy()
        print(f"\nMCMC - MLE Sharpe {d:+.2f}, 90% CI [{lo:+.2f}, {hi:+.2f}] (paired 21-day block bootstrap, 2000 draws); "
              f"daily return difference HAC t {_hac(dd):+.2f}")


def sharpe(r):
    return r.mean() / r.std() * np.sqrt(252)


def paired_sharpe(x, y, block=21, n=2000, seed=0):
    """Sharpe(x) - Sharpe(y) on common days, with a 90% interval from resampling 21-day blocks of both together."""
    i = x.index.intersection(y.index)
    X = np.c_[x.reindex(i), y.reindex(i)]
    st = np.random.default_rng(seed).integers(0, len(X) - block, (n, len(X) // block))
    sr = lambda a: a.mean(0) / a.std(0) * np.sqrt(252)
    bs = np.array([np.subtract(*sr(X[j])) for j in (st[:, :, None] + np.arange(block)).reshape(n, -1)])
    return float(np.subtract(*sr(X))), float(np.quantile(bs, .05)), float(np.quantile(bs, .95))

if __name__ == "__main__":
    main()
