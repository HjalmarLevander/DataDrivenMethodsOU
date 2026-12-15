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
    return L, done, e.mstops


@pytest.mark.parametrize("method,stop,market", [("mle", None, None), ("mcmc", None, None), ("mle", 1.0, None),
                                                ("mle", None, 0.002)])
def test_future_prices_do_not_change_past_decisions(method, stop, market):
    c = cfg()
    c["posterior"]["draws"] = 64
    c["rule"]["stop"] = stop
    c["rule"].update(market_stop=market, market_timeout=20)   # 0.002: three market stops, around both cuts
    rng = np.random.default_rng(0)
    G = [fly(i, simulate_ou(220, np.log(2) / 8, 1.5, rng)) for i in range(3)]
    L0, done0, stops0 = run(G, method, c)
    assert len(stops0) > 0 if market else not stops0
    for cut in (90, 150):
        H = [dict(g) for g in G]
        for g in H:
            for k in ("y1", "vol", "scan"):
                g[k] = g[k].copy()
            g["y1"][cut + 1:] += rng.normal(0, 3, len(g["y1"]) - cut - 1) + 5.0
            g["vol"][cut + 1:] *= 0.01
            g["scan"][cut + 1:] *= 10
        L1, done1, stops1 = run(H, method, c)
        day = G[0]["date"][cut]
        assert L0[L0.index <= day].equals(L1[L1.index <= day]), (method, cut)
        entered = lambda d, day=day: sorted(x[:3] for x in d if x[1] <= day)    # fly, entry, lots
        closed = lambda d, day=day: sorted(x for x in d if x[3] <= day)         # and exit day and why
        assert entered(done0) == entered(done1) and closed(done0) == closed(done1), (method, cut)
        assert [s for s in stops0 if s[0] <= day] == [s for s in stops1 if s[0] <= day], (method, cut)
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


def test_market_stop_closes_the_market_and_blocks_it():
    """Two CL flies and one NG fly: the CL fly that runs away after its fill takes the CL market 2% of equity below its
    peak, so every open CL fly is closed at the next close (why = market) and CL takes no entry for market_timeout
    sessions; NG keeps trading."""
    c = cfg()
    c["rule"].update(market_stop=0.02, market_timeout=50)
    rng = np.random.default_rng(3)
    xs = [simulate_ou(220, np.log(2) / 8, 1.5, rng) for _ in range(3)]
    make = lambda xs: [fly(0, xs[0]), fly(1, xs[1]), dict(fly(2, xs[2]), tk="NG", fly="NG[F2][G0][H0]")]
    G = make(xs)
    _, T0 = Engine(G, *window(G), method="mle", cfg=c).run()
    first = T0[T0.fly.str.startswith("CL[F0]")].iloc[0]
    k = int(np.searchsorted(G[0]["date"], np.datetime64(first.entry)))
    xs[0] = xs[0].copy()
    xs[0][k + 1:] -= first.side * 50.0               # $50k against a ~1 lot fly on a $1M book: 5% of equity
    G = make(xs)
    e = Engine(G, *window(G), method="mle", cfg=c)
    _, T = e.run()
    day, tk, dd = e.mstops[0]
    assert tk == "CL" and dd >= 0.02 and day == G[0]["date"][k + 1]
    t = T[T.fly.str.startswith("CL[F0]")].iloc[0]
    assert t.why == "market" and t.hold == 2         # flagged at the close of the jump, closed at the next close
    stopped = T[T.fly.str.startswith("CL") & (T.entry <= day) & (T.exit > day)]
    assert (stopped.why == "market").all()           # every CL fly open at the trigger went with it
    end = G[0]["date"][k + 1 + 50]
    assert not ((T.fly.str.startswith("CL")) & (T.entry > day) & (T.entry <= end)).any()
    assert ((T.fly.str.startswith("NG")) & (T.entry > day) & (T.entry <= end)).any()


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
