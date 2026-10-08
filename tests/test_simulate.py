"""Tests for the simulator: the scenarios must generate what they claim."""
import numpy as np
import pytest

from ouspread.simulate import scenarios


@pytest.mark.parametrize("name", scenarios.available())
def test_scenario_produces_a_well_formed_path(name):
    path = scenarios.get(name)(800, np.random.default_rng(0))
    assert path.y.shape == (800,)
    assert path.kappa.shape == (800,)
    assert np.all(np.isfinite(path.y))


def test_constant_scenario_has_constant_parameters():
    p = scenarios.get("constant")(500, np.random.default_rng(0))
    assert p.is_stationary_params


def test_break_scenarios_do_not(self=None):
    for name in ["kappa_break", "vol_jump", "vol_drift", "breakdown"]:
        p = scenarios.get(name)(900, np.random.default_rng(0))
        assert not p.is_stationary_params, name


def test_vol_jump_doubles_the_sd():
    p = scenarios.get("vol_jump")(1000, np.random.default_rng(0))
    assert p.s[-1] / p.s[0] == pytest.approx(2.0)


def test_observation_noise_keeps_the_latent_path():
    """The latent series must be retained so the noise penalty is measurable."""
    p = scenarios.get("observation_noise")(1000, np.random.default_rng(0))
    assert p.x is not None
    assert np.std(p.y) > np.std(p.x)


def test_random_walk_is_flagged_as_the_null():
    p = scenarios.get("random_walk")(1000, np.random.default_rng(0))
    assert p.meta.get("is_null") is True


def test_breakdown_drifts_only_after_the_midpoint():
    p = scenarios.get("breakdown_hard")(2000, np.random.default_rng(0))
    assert np.diff(p.y[1000:]).mean() > 0.0004 > abs(np.diff(p.y[:1000]).mean())      # drift 8e-4/day after, ~0 before
    assert np.isnan(p.s[-1]) and p.meta["is_null"]
