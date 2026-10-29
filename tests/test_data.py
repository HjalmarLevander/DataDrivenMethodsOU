"""Data-layer contract: fixed pairs only, correct units, deadlines respected, eligibility as the proposal states."""
import numpy as np
import pandas as pd
import pytest

from ouspread.data import pull

pytestmark = pytest.mark.skipif(not (pull.RAW_DIR / "contracts.parquet").exists(), reason="raw Datastream cache not present")


@pytest.fixture(scope="module", params=["G", "D"])
def panel(request):
    return pull.pair_panel(request.param)


def test_spread_is_42_product_minus_crude():
    p, rb, cl = pull.pair_panel("G"), pull.load_contracts("RB"), pull.load_contracts("CL")
    M, t = pd.Period("2014-07", "M"), pd.Timestamp("2014-06-02")
    leg = lambda d: d[(d.M == M) & (d.date == t)].settle.item()
    assert p[(p.M == M) & (p.date == t)].level.item() == pytest.approx(42 * leg(rb) - leg(cl))


def test_no_row_after_deadline_and_left_counts_down(panel):
    assert (panel.date <= panel.deadline).all() and (panel.left >= 0).all()
    one = panel[panel.M == pd.Period("2015-03", "M")]
    assert (np.diff(one.left.values) == -one.gap.values[1:]).all()          # sessions left fall by the session gap


def test_obs_counts_prior_settlements_of_the_same_pair(panel):
    one = panel[panel.M == pd.Period("2015-03", "M")]
    assert (one.obs.values == np.arange(len(one))).all()


def test_eligible_picks_nearest_month_with_enough_life(panel):
    t = pd.Timestamp("2014-06-02"); M = pull.eligible(panel, t, need_left=27)
    row = panel[(panel.date == t) & (panel.M == M)].iloc[0]
    assert row.left >= 27 and row.obs >= 252 and row.vol_ok
    nearer = panel[(panel.date == t) & (panel.M < M) & (panel.left >= 27) & panel.vol_ok & (panel.obs >= 252)]
    assert nearer.empty
