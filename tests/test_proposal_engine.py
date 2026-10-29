"""The proposal's execution engine: accounting, no look-ahead, and the exit rules it promises."""
import numpy as np
import pandas as pd
import pytest

from ouspread.backtest.proposal import POLICIES, Config, Fits, run
from ouspread.data import pull

pytestmark = pytest.mark.skipif(not (pull.RAW_DIR / "contracts.parquet").exists(), reason="raw Datastream cache not present")
CFG = Config()


@pytest.fixture(scope="module")
def fits():
    return Fits("G", CFG)


@pytest.fixture(scope="module")
def result(fits):
    return run(fits, POLICIES["mle"], CFG, "2010-01-01", "2012-12-31")


def test_pnl_reconciles_with_ledger(result, fits):
    pnl, tr = result
    # every dollar up to the last exit is accounted for by completed trades (later days belong to a still-open position)
    assert pnl[pnl.index <= tr.exit_fill.max()].sum() == pytest.approx(tr.net.sum(), abs=1e-9)


def test_no_lookahead(fits):
    """Cutting the future off must not change any trade completed before the cut."""
    _, a = run(fits, POLICIES["mle"], CFG, "2010-01-01", "2011-06-30")
    _, b = run(fits, POLICIES["mle"], CFG, "2010-01-01", "2012-12-31")
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b.iloc[: len(a)].reset_index(drop=True))


def test_exit_rules(result, fits):
    _, tr = result
    assert (tr.held <= CFG.hold).all()
    left = [fits.series[M].left[t] for M, t in zip(tr.M, tr.exit_fill)]
    assert (np.array(left) >= CFG.buffer).all()
    assert (tr.fill > tr.signal).all() and (tr.exit_fill > tr.exit_signal).all()      # fills strictly after decisions
    nxt = tr.signal.values[1:]; assert (nxt > tr.exit_fill.values[:-1]).all()          # no re-entry on an exit's fill day
    lv = lambda r: fits.series[r.M].level[r.exit_signal]
    for _, r in tr.iterrows():                                                          # each exit fired for its stated reason
        X = lv(r) - r.mu_e
        if r.exit_reason == "profit": assert r.q * X >= r.m0_e
        if r.exit_reason == "stop": assert -r.q * X >= r.stop_e and r.stop_e >= CFG.stop * r.s0_e
