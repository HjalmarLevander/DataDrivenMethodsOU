"""Leakage guard for the futures engine: wreck every price after day t and nothing decided at or before t may change
(signals, fills, sizes, the daily book log)."""
import numpy as np
import pytest
from synth import cfg, fly, window

from project.futures.engine import Engine
from project.models import simulate_ou


def run(G, method, c):
    e = Engine(G, *window(G), method=method, cfg=c)
    L, T = e.run()
    done = [(r.fly, r.entry, r.lots, r.exit, r.why) for r in T.itertuples()] if len(T) else []
    return L, done


@pytest.mark.parametrize("method,stop,size", [("mle", None, "notional"), ("mcmc", None, "notional"),
                                              ("mle", 1.0, "notional"), ("mle", None, "risk"), ("mle", None, "cap"),
                                              ("mleb", None, "notional")])
def test_future_prices_do_not_change_past_decisions(method, stop, size):
    c = cfg()
    c["posterior"]["draws"] = 64
    c["rule"]["stop"] = stop
    c["book"].update(size=size, risk=0.0005)
    rng = np.random.default_rng(0)
    G = [fly(i, simulate_ou(220, np.log(2) / 8, 1.5, rng)) for i in range(3)]
    L0, done0 = run(G, method, c)
    for cut in (90, 150):
        H = [dict(g) for g in G]
        for g in H:
            for k in ("y1", "vol", "scan"):
                g[k] = g[k].copy()
            g["y1"][cut + 1:] += rng.normal(0, 3, len(g["y1"]) - cut - 1) + 5.0
            g["vol"][cut + 1:] *= 0.01
            g["scan"][cut + 1:] *= 10
        L1, done1 = run(H, method, c)
        day = G[0]["date"][cut]
        assert L0[L0.index <= day].equals(L1[L1.index <= day]), (method, cut)
        entered = lambda d, day=day: sorted(x[:3] for x in d if x[1] <= day)    # fly, entry, lots
        closed = lambda d, day=day: sorted(x for x in d if x[3] <= day)         # and exit day and why
        assert entered(done0) == entered(done1) and closed(done0) == closed(done1), (method, cut)
    assert len(done0) > 0


def test_stop_exits_a_trade_that_runs_away():
    """A fly that jumps far from its centre after the fill is stopped out (at the next close), not held to expiry."""
    c = cfg()
    c["rule"]["stop"] = 1.0
    rng = np.random.default_rng(3)
    x = simulate_ou(220, np.log(2) / 8, 1.5, rng)
    G = [fly(0, x)]
    _, T0 = Engine(G, *window(G), method="mle", cfg=c).run()
    assert len(T0) > 0
    first = T0.iloc[0]
    k = int(np.searchsorted(G[0]["date"], np.datetime64(first.entry)))
    x2 = x.copy()
    x2[k + 1:] -= first.side * 50.0                  # the fly runs away from the centre the day after the fill
    G2 = [fly(0, x2)]
    _, T = Engine(G2, *window(G2), method="mle", cfg=c).run()
    t = T.iloc[0]
    assert t.why == "stop" and t.hold == 2           # flagged at the close after the jump, closed at the next close


def test_position_log_adds_up_to_days_and_trades():
    """The engine's per-position log: by day it sums to the book's daily P&L, by trade to the trade's P&L."""
    import pandas as pd
    c = cfg()
    c["rule"]["stop"] = 1.0
    rng = np.random.default_rng(5)
    G = [fly(i, simulate_ou(220, np.log(2) / 8, 1.5, rng)) for i in range(3)]
    e = Engine(G, *window(G), method="mle", cfg=c)
    L, T = e.run()
    M = pd.DataFrame(e.marks, columns=["date", "fly", "entry", "pnl"])
    assert len(T) > 0
    by_day = M.groupby("date").pnl.sum().reindex(L.index).fillna(0.0)
    assert np.allclose(by_day.to_numpy(), L.pnl.to_numpy(), rtol=0, atol=1e-6)
    by_trade = M.groupby(["fly", "entry"]).pnl.sum()
    assert np.allclose([by_trade[(r.fly, np.datetime64(r.entry))] for r in T.itertuples()], T.pnl, rtol=0, atol=1e-6)


def sized_book(size, risk, seed=7):
    """Fractional lots on three OU flies: the trades, each one's typical daily $ move per lot at its signal, and the
    equity the fill was sized on."""
    import pandas as pd
    c = cfg()
    c["book"].update(lots="fractional", size=size, risk=risk)
    rng = np.random.default_rng(seed)
    G = [fly(i, simulate_ou(220, np.log(2) / 8, 1.5, rng)) for i in range(3)]
    e = Engine(G, *window(G), method="mle", cfg=c)
    L, T = e.run()
    by = {g["fly"] + "'12": g for g in G}
    sd, eq = [], []
    for r in T.itertuples():
        g = by[r.fly]
        t = int(np.searchsorted(g["date"], np.datetime64(r.signal)))
        x = g["y1"][max(t - 60, 0):t + 1] - g["y2"][max(t - 60, 0):t + 1]
        sd.append(np.std(np.diff(x), ddof=1) * g["pv"])
        M = pd.DataFrame(e.marks, columns=["date", "fly", "entry", "pnl"])          # equity before the fill-day fills
        day = np.datetime64(r.entry)
        eq.append(L.equity[L.index < day].iloc[-1] + M[(M.date == day) & (M.entry != M.date)].pnl.sum()
                  if (L.index < day).any() else e.capital)
    return T, np.array(sd), np.array(eq)


def test_risk_sizing_gives_every_trade_the_same_daily_move():
    """size risk: lots x (60-session sd of the fly's daily change, $ per lot) = risk x equity, for every trade."""
    T, sd, eq = sized_book("risk", 0.0005)
    assert len(T) > 3
    assert np.allclose(T.lots * sd / eq, 0.0005, rtol=1e-9)


def test_cap_sizing_only_cuts():
    """size cap: the smaller of the notional size and the risk size, and the test cuts some trades but not all."""
    T0, sd0, eq0 = sized_book("notional", None)
    risk = float(np.median(T0.lots * sd0 / eq0))     # the median trade's daily move: cuts about half of them
    T, sd, eq = sized_book("cap", risk)
    assert list(T.fly) == list(T0.fly) and list(T.entry) == list(T0.entry)
    by_risk = risk * eq / sd
    notional = T0.lots * eq / eq0                    # the notional size is a share of equity: at this run's equity
    assert np.allclose(T.lots, np.minimum(notional, by_risk), rtol=1e-9)
    assert (by_risk < notional).any() and (by_risk > notional).any()
