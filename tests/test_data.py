"""The crack-spread data (part B): fixed delivery months, correct units, deadlines respected, the held contract.

Restored from the checkpoint's tests/test_data.py (commit 3e0ca1c), ported from ouspread to project.data. Needs the
WRDS data (`make data`); skipped without it.
"""
import numpy as np
import pandas as pd
import pytest

from project import data as D
from project.paths import PROCESSED, RAW, config

pytestmark = pytest.mark.skipif(not (RAW / "contracts.parquet").exists() or not (PROCESSED / "pair_G.parquet").exists(),
                                reason="WRDS crack data not present (make data)")


@pytest.fixture(scope="module", params=["G", "D"])
def panel(request):
    return pd.read_parquet(PROCESSED / f"pair_{request.param}.parquet")


def test_spread_is_42_product_minus_crude():
    codes = config()["data"]["codes"]
    p, rb, cl = pd.read_parquet(PROCESSED / "pair_G.parquet"), D.load_leg("RB", codes), D.load_leg("CL", codes)
    M, t = pd.Period("2014-07", "M"), pd.Timestamp("2014-06-02")
    leg = lambda d: d[(d.M == M) & (d.date == t)].settle.item()
    assert p[(p.M == str(M)) & (p.date == t)].level.item() == pytest.approx(42 * leg(rb) - leg(cl))


def test_no_row_after_deadline_and_left_counts_down(panel):
    """Sessions left to the deadline are never negative and fall by at least one each row of one delivery month."""
    assert (panel.left >= 0).all()
    one = panel[panel.M == "2015-03"]
    assert len(one) > 100 and (np.diff(one.left.values) <= -1).all()


def test_obs_counts_prior_settlements_of_the_same_pair(panel):
    one = panel[panel.M == "2015-03"]
    assert (one.obs.values == np.arange(len(one))).all()


def test_held_contract_is_the_nearest_month_with_enough_life(panel):
    t = pd.Timestamp("2014-06-02")
    M = D.held_contracts(panel, need_left=27).loc[t]
    row = panel[(panel.date == t) & (panel.M == M)].iloc[0]
    assert row.left >= 27 and row.obs >= 252 and row.vol_ok
    nearer = panel[(panel.date == t) & (panel.M < M) & (panel.left >= 27) & panel.vol_ok & (panel.obs >= 252)]
    assert nearer.empty
