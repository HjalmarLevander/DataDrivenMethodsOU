"""Future perturbations cannot alter prior execution or the fitting window."""

import numpy as np
import pandas as pd
from project import evaluation as E, features as F


def test_future_perturbation_changes_nothing_before_the_cut():
    cfg = E.Config(window=30, refit=5)
    base = E.SyntheticFits(cfg, seed=4, n=180)
    # Test MLE execution directly; independent quadrature tests cover the sampler.
    pa, ta = E.run(base, F.mle_policy, cfg, base.calendar[0], base.calendar[-1])
    for cut in (60, 91, 120):
        changed = E.SyntheticFits(cfg, seed=4, n=180)
        month = next(iter(changed.series))
        changed.series[month].loc[changed.calendar[cut] :, "level"] += 100
        pb, tb = E.run(changed, F.mle_policy, cfg, changed.calendar[0], changed.calendar[-1])
        np.testing.assert_array_equal(pa.iloc[:cut], pb.iloc[:cut])
        pd.testing.assert_frame_equal(
            ta[ta.exit_fill < base.calendar[cut]].reset_index(drop=True),
            tb[tb.exit_fill < base.calendar[cut]].reset_index(drop=True),
        )
        before = base.calendar[cut - 1]
        np.testing.assert_array_equal(
            base.window(month, before)[0], changed.window(month, before)[0]
        )


def test_fills_are_next_session():
    cfg = E.Config(window=3)
    fits = E.SyntheticFits(cfg, seed=0, n=12)
    month = next(iter(fits.series))
    fits.series[month]["level"] = np.r_[np.zeros(4), -2, -2, 1, 1, 1, 1, 1, 1]
    fits.mle = lambda *a: (0.0, 1.0, 0.03, 1.0)
    pnl, tr = E.run(fits, F.mle_policy, cfg, fits.calendar[0], fits.calendar[-1])
    assert pnl.iloc[:5].sum() == 0
    assert pnl.iloc[5] == -0.025
    assert pnl.iloc[6] == 3
    assert tr.iloc[0].fill == fits.calendar[5]
