"""Fills reserve their entry cost, so a book filled to the leverage cap on flat prices is never margin-called;
an adverse shock is, and the cut leaves equity covering initial margin."""
import numpy as np
import pytest
from synth import cfg, fly, window

from project.futures.engine import Engine, Signal


def filled_book(model, lots, n=40, days=30, shock=None):
    c = cfg(model=model)
    c["book"]["lots"] = lots
    G = [fly(i, np.zeros(days)) for i in range(n)]
    if shock is not None:
        for g in G:
            g["y1"][shock:] += 30.0                          # short flies: X up by 30 = -$30k per lot
    e = Engine(G, *window(G), method="mle0", cfg=c)
    days_ = G[0]["date"]
    e.step(days_[0])
    for fl in e.flies:                                       # a short signal on every fly, edge 1.0 price unit
        cost = 2 * c["cost"]["per_side"] * 400
        fl.pending = Signal(0, -1, -1.0, cost, cost, 1.0 - cost, 1.0, 10.0)
    e.step(days_[1])
    return e, days_


@pytest.mark.parametrize("model", ["gross_pct", "span"])
@pytest.mark.parametrize("lots", ["nearest", "fractional"])
def test_fill_to_cap_flat_prices_no_calls(model, lots):
    e, days = filled_book(model, lots)
    today = {i: 1 for i in range(len(e.flies))}
    gross, lot = e.gross_open(today), e.gross[0][1]
    assert gross <= e.lev * e.equity * (1 + 1e-12)                       # entry cost reserved: still inside the cap
    assert gross > e.lev * e.equity - (lot if lots == "nearest" else 1e-6 * e.equity)   # and filled to it
    for d in days[2:]:
        e.step(d)
    assert e.calls == []


def test_adverse_shock_is_called_and_cut_to_initial_margin():
    e, days = filled_book("gross_pct", "fractional", shock=5)
    for d in days[2:6]:
        e.step(d)
    assert len(e.calls) == 1 and e.calls[0][0] == days[5]
    today = {i: 5 for i in range(len(e.flies))}
    assert e.equity >= e.init_mult * e.maint(today) * (1 - 1e-9)


def test_position_log_adds_up_through_a_margin_call():
    """Each position's logged P&L (marks, costs and the cut's cost) sums to the book's daily P&L on every day."""
    import pandas as pd
    e, days = filled_book("gross_pct", "fractional", shock=5)
    for d in days[2:8]:
        e.step(d)
    assert len(e.calls) == 1
    M = pd.DataFrame(e.marks, columns=["date", "fly", "entry", "pnl"]).groupby("date").pnl.sum()
    L = pd.DataFrame(e.log, columns=["date", "equity", "pnl", "n_open", "gross", "maint"]).set_index("date").pnl
    assert np.allclose(M.reindex(L.index).fillna(0.0).to_numpy(), L.to_numpy(), rtol=0, atol=1e-6)
