"""Annual re-selection (select.mode = annual): year Y's list may use data up to Dec 31 of Y-1 only.

Every settlement, volume and open interest after the cut is replaced by noise and the list must not move (fly set,
statistic, p, selected).  Positive control: the same noise BEFORE the cut must change it, so the test can see a leak.
Needs futspread's price data; skipped without it.
"""
import numpy as np
import pandas as pd
import pytest

U = pytest.importorskip("project.futures.universe")
from project.futures import select as S

TICKER, NREP = "LE", 20


def _wreck(px, lo, hi, seed):
    """Noise on every row dated in (lo, hi]: settlement x U(0.5, 1.5), random volume and open interest."""
    rng = np.random.default_rng(seed)
    out = {}
    for k, v in px.items():
        v = v.copy()
        m = (v.date > lo) & (v.date <= hi)
        n = int(m.sum())
        if n:
            v.loc[m, "settlement"] = v.loc[m, "settlement"].to_numpy(float) * rng.uniform(0.5, 1.5, n)
            for col in ("volume", "oi"):
                if col in v:
                    v.loc[m, col] = rng.integers(0, 5000, n)
        out[k] = v
    return out


def _score(monkeypatch, cut, wreck=None):
    real = U.prices
    if wreck is not None:
        lo, hi = wreck
        monkeypatch.setattr(U, "prices", lambda tk: _wreck(real(tk), lo, hi, 1))
    rows = S._ticker(TICKER, cut, np.datetime64(cut), NREP, cut)
    monkeypatch.setattr(U, "prices", real)
    return pd.DataFrame(rows).set_index("fly").sort_index()


@pytest.fixture
def data(monkeypatch):
    try:
        U.prices(TICKER)
    except (OSError, KeyError, ValueError) as e:  # no WRDS / futspread data on this machine
        pytest.skip(f"no price data: {e}")
    monkeypatch.setattr(U, "DATA_END", pd.Timestamp("2025-12-31"))   # so there IS data after every cut to wreck


@pytest.mark.parametrize("year", [2008, 2019])
def test_data_after_the_cut_does_not_change_the_list(data, monkeypatch, year):
    cut = pd.Timestamp(f"{year - 1}-12-31")
    clean = _score(monkeypatch, cut)
    assert len(clean) >= 3
    wrecked = _score(monkeypatch, cut, wreck=(cut, pd.Timestamp("2025-12-31")))
    pd.testing.assert_frame_equal(clean, wrecked)


def test_data_before_the_cut_does_change_it(data, monkeypatch):
    cut = pd.Timestamp("2018-12-31")
    clean = _score(monkeypatch, cut)
    wrecked = _score(monkeypatch, cut, wreck=(pd.Timestamp("2015-12-31"), cut))
    assert not np.allclose(clean.t.to_numpy(), wrecked.reindex(clean.index).t.to_numpy(), equal_nan=True)


def test_every_market_has_a_tick_size():
    """Annual re-selection can pick any market of the universe, so each needs a tick size for the cost model."""
    from project.paths import config
    tick = config()["flies"]["cost"]["tick"]
    assert [t for t in U.TICKERS if t not in tick] == []
