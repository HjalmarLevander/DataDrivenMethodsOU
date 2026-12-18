"""--lev is pure leverage: every position x k leaves the Sharpe ratio unchanged and multiplies returns and leverage."""
import numpy as np
import pandas as pd

from project import evaluation as E
from project.futures.engine import scaled


def book(n=600, seed=0):
    """A 10x book of three overlapping trades whose position log (entry cost, daily marks, exit cost) adds up to the
    daily P&L, as the engine's does."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2012-01-02", periods=n)
    rows = []
    for fly, (a, b) in {"A'12": (5, 250), "B'12": (100, 400), "C'13": (380, 590)}.items():
        rows.append((days[a], fly, days[a], -150.0))
        rows += [(days[t], fly, days[a], rng.normal(80, 1500)) for t in range(a + 1, b + 1)]
        rows.append((days[b], fly, days[a], -150.0))
    P = pd.DataFrame(rows, columns=["date", "fly", "entry", "pnl"])
    pnl = P.groupby("date").pnl.sum().reindex(days, fill_value=0.0)
    eq = 1e6 + pnl.cumsum()
    L = pd.DataFrame({"equity": eq, "pnl": pnl, "gross": 5 * eq, "maint": 0.02 * eq})
    T = P.groupby(["fly", "entry"], as_index=False).pnl.sum().assign(notional=2e6, lots=4.0, worst=-0.01)
    return L, T.assign(bp=T.pnl / T.notional * 1e4), pnl / eq.shift().fillna(1e6), P


def test_scale_multiplies_returns_and_keeps_sharpe():
    L, T, r, P = book()
    for k in (0.5, 2.0, 4.0):
        L2, _, r2, _ = scaled(L, T, r, k, 1e6, P)
        assert np.isclose(E.sharpe(r2), E.sharpe(r))
        assert np.allclose(r2, k * r)
        assert np.allclose(L2.gross / L2.equity, 5 * k) and np.allclose(L2.maint / L2.equity, 0.02 * k)
        assert np.allclose(L2.equity.diff().iloc[1:], L2.pnl.iloc[1:])


def test_scaled_trades_add_up_to_the_equity_change():
    L, T, r, P = book()
    assert np.isclose(T.pnl.sum(), L.equity.iloc[-1] - 1e6)
    for k in (0.5, 4.0):
        L2, T2, _, P2 = scaled(L, T, r, k, 1e6, P)
        assert np.isclose(T2.pnl.sum(), L2.equity.iloc[-1] - 1e6)
        assert np.allclose(P2.groupby("date").pnl.sum().reindex(L2.index, fill_value=0.0), L2.pnl)
        assert not np.isclose(T2.pnl.sum(), k * T.pnl.sum())            # compounding: not the flat k x the book's P&L
        assert np.allclose(T2.bp, T2.pnl / T2.notional * 1e4)
        assert np.isclose(T2.lots.iloc[0], k * T.lots.iloc[0])           # first trade: both books still at $1M
        assert np.allclose(T2.worst, k * T.worst)


def test_yearly_rows_add_up():
    r = pd.Series(np.r_[np.full(252, 1e-3), np.full(252, -5e-4)], index=pd.bdate_range("2012-01-02", periods=504))
    eq = 1e6 * (1 + r).cumprod()
    L = pd.DataFrame({"equity": eq})
    T = pd.DataFrame({"exit": [r.index[10], r.index[300], r.index[400]], "pnl": [5.0, -1.0, 2.0]})
    Y = E.yearly(L, T, r)
    assert list(Y.trades) == [1, 2, 3]
    r12 = r[r.index.year == 2012]
    assert np.isclose(Y.loc[2012, "return"], (1 + r12).prod() ** (252 / len(r12)) - 1)
    assert Y.loc[2013, "max_dd"] > 0 and np.isclose(Y.loc[2013, "max_dd"], 1 - (1 - 5e-4) ** (r.index.year == 2013).sum())
    assert np.isclose(Y.calmar.iloc[-1], Y["return"].iloc[-1] / Y.max_dd.iloc[-1])


def test_progress_equity_is_the_scaled_book():
    """The engine's progress line at lev 40 (scale 4) shows the same equity as engine.scaled on its daily log."""
    import numpy as np
    from synth import cfg, fly, window

    from project.futures.engine import Engine, returns
    from project.models import simulate_ou
    rng = np.random.default_rng(5)
    G = [fly(i, simulate_ou(220, np.log(2) / 8, 1.5, rng)) for i in range(3)]
    e = Engine(G, *window(G), method="mle0", cfg=cfg())
    e.scale = 4.0
    L, T = e.run()
    L, r = returns(L, e.capital, e.hi)
    out, *_ = scaled(L, T, r, 4.0, e.capital, pd.DataFrame(e.marks, columns=["date", "fly", "entry", "pnl"]))
    assert len(T) > 0 and np.isclose(e.shown, out.equity.iloc[-1], rtol=1e-12)
