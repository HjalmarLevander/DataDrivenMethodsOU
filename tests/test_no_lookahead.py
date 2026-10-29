"""Leakage guard: change the data AFTER a cut-off and nothing decided before it may change (fits, entries, exits, P&L)."""
import importlib.util

import numpy as np

from project import evaluation as E
from project import models as M
from project.paths import ROOT

spec = importlib.util.spec_from_file_location("extend", ROOT / "scripts" / "04_extend.py"); ext = importlib.util.module_from_spec(spec); spec.loader.exec_module(ext)


def fits(x):
    return ext.fits_for(x, range(300, 700, 5), 0.03, np.random.default_rng(1))


def test_future_perturbation_changes_nothing_before_the_cut():
    """For many cut points, including the day after each refit: wreck x[cut:]; every fit anchored before the cut and the daily P&L
    before the cut must be identical. (A one-day look-ahead in the fit window fails this test; checked by mutation.)"""
    rng = np.random.default_rng(0); x = M.simulate_ou(800, np.log(2) / 15, 1.0, rng); base = fits(x)
    for cut in (351, 401, 456, 497, 501, 600):
        y = x.copy(); y[cut:] += rng.normal(0, 3, len(x) - cut) + 5.0; per = fits(y)
        for p in base:
            for a in base[p]:
                if a < cut:
                    assert np.allclose(base[p][a][:4], per[p][a][:4]), (p, a, cut)
            assert np.array_equal(E.backtest(x, base[p], 0.03)[0][:cut], E.backtest(y, per[p], 0.03)[0][:cut]), (p, cut)


def test_fills_are_next_session():
    x = np.r_[np.zeros(260), -5.0, -5.0, 0.0, 0.0, 0.0]                        # signal at 260; P&L must start only from the fill at 261
    pnl, tr, _ = E.backtest(x, {259: (0.0, 1.0, 10.0, 1.0, None)}, 0.0)
    assert pnl[:262].sum() == 0 and pnl[262] == 5.0
