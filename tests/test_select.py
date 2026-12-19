"""The OU check that picks the flies (futures/select.py): a fly trades only if its earlier contract years reject a
random walk, judged against the fly's own simulated random walks.

Ported in spirit from the checkpoint's tests/test_validate.py (the ouspread reversion check, removed with ouspread):
the same four facts, now tested on the filter that picks every traded fly. Six synthetic contract years of 250
sessions. Needs futspread (select imports the universe); skipped without it.
"""
import numpy as np
import pandas as pd
import pytest

S = pytest.importorskip("project.futures.select")
from project.models import simulate_ou
from project.paths import config

END, NREP = pd.Timestamp("2010-12-31"), 200
P_MAX = config()["flies"]["select"]["p_max"]


def years(path, seed, n_years=6, n=250):
    """Contract years in the engine's format: X = y1 - y2 follows `path`, y2 is flat."""
    rng, out = np.random.default_rng(seed), []
    for j in range(n_years):
        start = np.datetime64(f"{2001 + j}-01-02")
        x = path(n, rng)
        out.append({"y1": 100.0 + x, "y2": np.full(n, 100.0), "date": np.arange(start, start + np.timedelta64(n, "D"))})
    return out


def walk(n, rng):
    return np.cumsum(rng.normal(0, 1, n))


def ou(half_life):
    return lambda n, rng: simulate_ou(n, np.log(2) / half_life, 1.0, rng)


def test_a_random_walk_is_not_selected():
    """Six random walks: none passes, although each looks mean reverting by its raw regression (finite half-life)."""
    for seed in range(6):
        s = S.score("RW", years(walk, seed), END, NREP)
        assert s["p"] > P_MAX and np.isfinite(s["half_life"]), seed


def test_a_fast_ou_is_selected_and_its_half_life_recovered():
    for seed in range(3):
        s = S.score("OU", years(ou(5), seed), END, NREP)
        assert s["p"] < P_MAX and 3 < s["half_life"] < 7, seed


def test_the_check_has_power_only_for_fast_reversion():
    """A half-life of 5 sessions is always caught; a half-life of 40 mostly is not. Slow reversion is hard to tell
    from a random walk on a few contract years, which is why the traded flies revert fast."""
    fast = [S.score("OU", years(ou(5), seed), END, NREP)["p"] < P_MAX for seed in range(3)]
    slow = [S.score("OU", years(ou(40), seed), END, NREP)["p"] < P_MAX for seed in range(3)]
    assert all(fast) and sum(slow) <= 1


def test_a_textbook_cutoff_would_call_random_walks_mean_reverting():
    """With one intercept per contract year, random walks give a Dickey-Fuller t below the textbook 5% value (-2.86)
    most of the time. That is why the filter compares each fly with its own simulated random walks instead."""
    t = np.array([S.df_t(years(walk, 100 + seed))[0] for seed in range(200)])
    assert np.median(t) < -2.86 and np.mean(t < -2.86) > 0.5
