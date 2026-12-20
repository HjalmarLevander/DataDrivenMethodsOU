"""The trading rule of the futures engine, one part at a time, on synthetic flies (no market data):
entry (MCMC vote, MLE band), the 80% fill rule, the exit at the centre or at the end of the fly-year, the cost charged,
and the size of a trade (5% of the book, the volume cap, whole lots)."""
import numpy as np
import pytest
from synth import cfg, fly, window

from project.futures import engine
from project.futures.engine import Engine, Signal
from project.models import m_star

LEVEL, PV = 5.0, 1000.0              # y1 = y2 = 5 at x = 0: gross notional (|y1| + |y2|) x pv = $10,000 per lot


def one_fly(x, method="mle0", **book):
    c = cfg()
    c["book"].update(book)
    G = [fly(0, x, pv=PV, level=LEVEL)]
    return Engine(G, *window(G), method=method, cfg=c), G[0], c


def warm(fl, n):
    """n closes at x = 0, so the fly is past its first `start` sessions and may signal on the next one."""
    for _ in range(n):
        fl.close(LEVEL, LEVEL, -100, True, True)


def costs(fl, x):
    c = 2 * fl.cost * (abs(LEVEL + x) + LEVEL)                   # 2.5 bp of every leg's notional, entry and exit
    return c, c + fl.slip_c                                      # what is paid; what the band allows for


# ---------------------------------------------------------------------------------------------------- entry
@pytest.mark.parametrize("share,signal", [(0.6, True), (0.5, True), (0.4, False)])
def test_mcmc_enters_when_at_least_half_the_draws_put_x_beyond_their_band(share, signal):
    e, _, c = one_fly(np.zeros(60), method="mcmc")
    fl = e.flies[0]
    warm(fl, c["posterior"]["start"])
    x = 1.0
    _, ce = costs(fl, x)
    near, far = 0.2, 5.0                                         # draws whose band is inside / outside x
    assert m_star(near, ce) < x < m_star(far, ce)
    n = 100
    s = np.where(np.arange(n) < share * n, near, far)
    fl.post.draws = lambda rng: (np.ones(n), s, np.zeros(n), np.zeros(n))
    fl.close(LEVEL + x, LEVEL, -100, True, True)
    assert (fl.pending is not None) == signal
    if signal:
        assert fl.pending.side == -1 and fl.pending.vote == pytest.approx(share)   # above the centre: sell


@pytest.mark.parametrize("x,signal", [(-1.01, True), (-0.99, False)])
def test_mle_enters_when_x_is_beyond_its_band(monkeypatch, x, signal):
    e, _, c = one_fly(np.zeros(60))
    fl = e.flies[0]
    warm(fl, c["posterior"]["start"])
    _, ce = costs(fl, x)
    s = 1.0
    band = float(m_star(s, ce))
    monkeypatch.setattr(engine, "mle_ar1", lambda *a: (0.1, s, 0.0))
    fl.close(LEVEL + x * band, LEVEL, -100, True, True)
    assert (fl.pending is not None) == signal
    if signal:
        assert fl.pending.side == 1                                                # below the centre: buy


# ---------------------------------------------------------------------------------------------------- fill, exit, cost
def trade(x, edge_share=1.0, slip=0.0, vol=1e4):
    """A short signal at close 0 with centre mu = -1 on a fly whose path is x; fill at close 1 if the edge holds."""
    e, g, c = one_fly(x)
    c["cost"]["slip_ticks"] = slip
    e.slip = slip
    g["vol"][:] = vol
    fl = e.flies[0]
    days = g["date"]
    e.step(days[0])
    cst, ce = costs(fl, 0.0)
    e1 = 1.0 - ce                                                # the edge at the fill (x = 0, mu = -1, short)
    fl.pending = Signal(0, -1, -1.0, cst, ce, e1 / edge_share, 1.0, 10.0)
    for d in days[1:]:
        e.step(d)
    return e, g, cst


@pytest.mark.parametrize("share,filled", [(0.81, True), (0.79, False)])
def test_fill_only_if_80_percent_of_the_edge_is_left(share, filled):
    """The edge at the fill is `share` of the signal-day edge: filled at 81%, skipped at 79%."""
    e, *_ = trade(np.zeros(30), edge_share=share)
    assert (len(e.trades) + len(e.open) > 0) == filled


def test_exit_at_the_centre_at_the_next_close():
    x = np.zeros(30)
    x[10:] = -1.5                                                # X passes the centre (-1) at close 10
    e, g, _ = trade(x)
    t = e.trades[0]
    assert t["why"] == "target" and t["exit"] == g["date"][11]   # exit decided at close 10, done at close 11
    assert t["hold"] == 10                                       # filled at close 1


def test_a_trade_that_never_reaches_the_centre_closes_on_the_last_session():
    """The fly-year ends 2 sessions before first notice (universe.py); the engine closes what is still open there."""
    e, g, _ = trade(np.zeros(30))
    t = e.trades[0]
    assert t["why"] == "expiry" and t["exit"] == g["date"][-1]


@pytest.mark.parametrize("slip", [0.0, 1.0])
def test_the_cost_charged_is_the_cost_stated(slip):
    """Round trip per lot: 2.5 bp of every leg's notional on entry and on exit, plus `slip` ticks on each of the 4
    contracts on entry and on exit."""
    x = np.zeros(30)
    x[10:] = -1.5
    e, _, cst = trade(x, slip=slip)
    t = e.trades[0]
    move = t["side"] * (-1.5 - 0.0) * PV * t["lots"]              # short from 0 to -1.5
    paid = t["lots"] * (cst * PV + 2 * slip * 4 * e.tick["CL"])
    assert t["pnl"] == pytest.approx(move - paid)


# ---------------------------------------------------------------------------------------------------- size
def test_a_trade_is_5_percent_of_the_book_at_10x_in_whole_lots():
    """W x lev x equity = 0.05 x 10 x $1M = $500,000 of gross notional = 50 lots of $10,000."""
    e, *_ = trade(np.zeros(30))
    assert e.trades[0]["lots"] == 50 and e.trades[0]["notional"] == pytest.approx(500_000)


def test_the_volume_cap_limits_a_trade_to_10_percent_of_the_thinnest_leg():
    """Volume 100 contracts on every leg; the middle leg is traded twice, so it allows 50 flies; 10% of that is 5."""
    e, *_ = trade(np.zeros(30), vol=100.0)
    assert e.trades[0]["lots"] == 5


@pytest.mark.parametrize("level,why", [(-0.99, "expiry"), (-1.0, "target"), (-1.01, "target")])
def test_exit_needs_x_to_reach_the_centre(level, why):
    """Short with centre mu = -1: X held just short of mu never exits at the target; at mu or just past it, it does."""
    x = np.zeros(30)
    x[10:] = level
    e, g, _ = trade(x)
    t = e.trades[0]
    assert t["why"] == why
    assert t["exit"] == (g["date"][11] if why == "target" else g["date"][-1])
