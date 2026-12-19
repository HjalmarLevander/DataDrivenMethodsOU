"""The futures universe: every market the selection can pick has a tick size for the cost model.

Restored from tests/test_annual_selection.py (deleted in 6c0215e with the annual re-selection code). Needs futspread.
"""
import pytest

U = pytest.importorskip("project.futures.universe")


def test_every_market_has_a_tick_size():
    from project.paths import config
    tick = config()["flies"]["cost"]["tick"]
    assert [t for t in U.TICKERS if t not in tick] == []
