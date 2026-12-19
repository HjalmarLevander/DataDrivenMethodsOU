"""The backtest of parts A and B: costs are charged, and the proposal's posterior gate only ever blocks an entry.

Restored from the checkpoint's tests/test_backtest.py (commit 3e0ca1c), ported from ouspread to project.evaluation
and project.features.
"""
import numpy as np

from project import evaluation as E
from project import features as F
from project import models as M


def _path():
    return M.simulate_ou(2000, np.log(2) / 10, 1.0, np.random.default_rng(0))


def _fits(x, gate=None):
    """The same fit at every close (centre 0, band 1, scale 1, exit at the centre): backtest stops 4 days after the last."""
    return {a: (0.0, 1.0, 1.0, 0.0, gate) for a in range(len(x))}


def test_costs_are_actually_charged():
    """Same fits, higher cost: the same trades, and the P&L falls by exactly the extra cost per trade."""
    x = _path()
    fits = _fits(x)
    cheap, tc, _ = E.backtest(x, fits, 0.0001)
    dear, td, _ = E.backtest(x, fits, 0.02)
    assert len(tc) == len(td) > 10
    assert dear.sum() < cheap.sum()
    assert np.allclose(tc - td, 0.02 - 0.0001)


def test_gate_vetoes_opening_but_never_traps_a_position():
    """A gate that is shut blocks every entry; a gate that shuts after the first entry still lets that trade exit."""
    x = _path()
    shut = _fits(x, lambda price, side: False)
    pnl, trades, _ = E.backtest(x, shut, 0.01)
    assert len(trades) == 0 and pnl.sum() == 0

    calls = []
    def once(price, side):
        calls.append(price)
        return len(calls) == 1
    _, trades, last = E.backtest(x, _fits(x, once), 0.01)
    assert len(trades) == 1 and last > 0                          # opened once, and closed


def test_posterior_gate_follows_the_proposal():
    """Proposal eq. (4): enter only if a share p0 of draws put the price beyond the band on the trade's side and the
    band's noise sd(m*) / mean(m*) is at most u0."""
    rng = np.random.default_rng(0)
    centre, s = rng.normal(0, 0.01, 500), np.full(500, 1.0)
    m = float(M.m_star(1.0, 0.1))
    assert F.posterior_gate(-1.5 * m, centre, s, 0.1, +1, 0.5, 0.2)          # far below: buy
    assert not F.posterior_gate(-0.5 * m, centre, s, 0.1, +1, 0.5, 0.2)      # inside the band
    assert not F.posterior_gate(+1.5 * m, centre, s, 0.1, +1, 0.5, 0.2)      # beyond, but on the selling side
    noisy = rng.uniform(0.2, 2.0, 500)
    assert not F.posterior_gate(-5.0, centre, noisy, 0.1, +1, 0.5, 0.2)      # band too uncertain
