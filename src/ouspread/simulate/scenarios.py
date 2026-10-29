"""Synthetic worlds with known truth.

This is the only place in the repo where the true parameters are knowable, which
makes it the only place an estimator can be *scored* rather than merely compared.
Build confidence here before touching market data: if a method cannot recover
parameters when the model is exactly right, nothing it says about real spreads
is worth reading.

A Scenario is a recipe for a path plus the ground truth that generated it. The
scenario list is deliberately fixed in advance (see report/research_log/PLAN.md): choosing
scenarios after seeing which ones a favoured method wins is specification search.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from ..core.ou import kappa_from_half_life, simulate_ou_tv

__all__ = ["Path", "Scenario", "SCENARIOS", "get", "available"]


@dataclass(frozen=True)
class Path:
    """A simulated spread together with the truth that produced it."""

    y: np.ndarray             # observed spread (what an estimator may see)
    kappa: np.ndarray         # true reversion speed, per step
    s: np.ndarray             # true stationary sd, per step
    x: np.ndarray | None = None   # latent spread, if observation noise was added
    meta: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return self.y.size

    @property
    def is_stationary_params(self) -> bool:
        return bool(np.ptp(self.kappa) == 0 and np.ptp(self.s) == 0)


@dataclass(frozen=True)
class Scenario:
    """Named generator of `Path`s."""

    name: str
    description: str
    build: Callable[[int, np.random.Generator], Path]

    def __call__(self, n: int, rng: np.random.Generator) -> Path:
        return self.build(n, rng)


# --------------------------------------------------------------- the scenarios
# Baseline parameters: 20-day half-life, 2% stationary sd. Roughly what a real
# equity-pair or crack spread looks like, so the simulated difficulty is honest.
BASE_HALF_LIFE = 20.0
BASE_S = 0.02


def _const(n, rng):
    """Correctly specified. Every method should do well; a method that loses
    here is broken, not merely unlucky."""
    kappa = np.full(n, kappa_from_half_life(BASE_HALF_LIFE))
    s = np.full(n, BASE_S)
    return Path(y=simulate_ou_tv(kappa, s, rng), kappa=kappa, s=s,
                meta={"scenario": "constant"})


def _kappa_break(n, rng):
    """Half-life jumps 20d -> 60d halfway. Rolling windows should lag; the
    question is by how long, and whether a filter re-converges faster."""
    kappa = np.full(n, kappa_from_half_life(BASE_HALF_LIFE))
    kappa[n // 2:] = kappa_from_half_life(60.0)
    s = np.full(n, BASE_S)
    return Path(y=simulate_ou_tv(kappa, s, rng), kappa=kappa, s=s,
                meta={"scenario": "kappa_break", "break_at": n // 2})


def _vol_jump(n, rng):
    """Stationary sd doubles halfway. This one moves m* directly, so it is the
    scenario where threshold errors cost real money."""
    kappa = np.full(n, kappa_from_half_life(BASE_HALF_LIFE))
    s = np.full(n, BASE_S)
    s[n // 2:] = 2.0 * BASE_S
    return Path(y=simulate_ou_tv(kappa, s, rng), kappa=kappa, s=s,
                meta={"scenario": "vol_jump", "break_at": n // 2})


def _vol_drift(n, rng):
    """Slow ramp in s rather than a jump: the case a long window handles badly
    and a short window handles noisily."""
    kappa = np.full(n, kappa_from_half_life(BASE_HALF_LIFE))
    s = np.full(n, BASE_S)
    a, b = n // 3, 2 * n // 3
    s[a:b] = np.linspace(BASE_S, 1.75 * BASE_S, b - a)
    s[b:] = 1.75 * BASE_S
    return Path(y=simulate_ou_tv(kappa, s, rng), kappa=kappa, s=s,
                meta={"scenario": "vol_drift"})


def _observation_noise(n, rng, noise_frac: float = 0.5):
    """Latent OU observed with additive white noise.

    The most important adversarial scenario in the set. White noise biases AR(1)
    kappa estimates upward, so a spread that is barely reverting can look
    strongly reverting. Only a state-space model can separate the two, and the
    `x` field holds the latent truth so the gap can be measured.
    """
    kappa = np.full(n, kappa_from_half_life(BASE_HALF_LIFE))
    s = np.full(n, BASE_S)
    x = simulate_ou_tv(kappa, s, rng)
    y = x + rng.normal(0.0, noise_frac * BASE_S, n)
    return Path(y=y, kappa=kappa, s=s, x=x,
                meta={"scenario": "observation_noise", "noise_frac": noise_frac})


def _random_walk(n, rng):
    """THE NULL. No mean reversion at all (kappa -> 0).

    Any method that reports a confident finite half-life here is measuring its
    own estimation bias. A short window demeaned in-sample produces an apparent
    half-life of a few tens of days on pure noise, so this scenario calibrates
    what "looks mean-reverting" means when nothing is. Truth arrays carry a
    nominal tiny kappa purely so the Path contract holds; do not score against
    it as if it were a real reversion speed.
    """
    y = np.cumsum(rng.normal(0.0, BASE_S / np.sqrt(BASE_HALF_LIFE), n))
    return Path(y=y, kappa=np.full(n, 1e-8), s=np.full(n, np.nan),
                meta={"scenario": "random_walk", "is_null": True})


def _breakdown(mu):
    """Mean reversion ends at the midpoint and the spread starts to drift by `mu` per day.

    The case a gate is for. A pure random walk is a martingale, so a mean-reversion trade there loses only its
    costs; a trending spread loses MORE, and that excess is all a gate can save. Same daily volatility before and
    after, so only the reversion and the drift change. No true kappa to score at the end, hence is_null.
    """
    def build(n, rng):
        kappa, s, b = np.full(n, kappa_from_half_life(BASE_HALF_LIFE)), np.full(n, BASE_S), n // 2
        y = simulate_ou_tv(kappa, s, rng)
        y[b:] = y[b - 1] + np.cumsum(mu + rng.normal(0.0, BASE_S * np.sqrt(2 * kappa[0]), n - b))
        kappa[b:], s[b:] = 1e-8, np.nan
        return Path(y=y, kappa=kappa, s=s, meta={"scenario": "breakdown", "break_at": b, "is_null": True})
    return build


SCENARIOS: dict[str, Scenario] = {
    s.name: s for s in [
        Scenario("constant", "Correctly specified OU, fixed parameters", _const),
        Scenario("kappa_break", "Half-life 20d -> 60d at the midpoint", _kappa_break),
        Scenario("vol_jump", "Stationary sd doubles at the midpoint", _vol_jump),
        Scenario("vol_drift", "Stationary sd ramps up over the middle third", _vol_drift),
        Scenario("observation_noise", "Latent OU plus additive white noise", _observation_noise),
        Scenario("random_walk", "NULL: no mean reversion at all", _random_walk),
        Scenario("breakdown_mild", "OU, then reversion ends and the spread drifts ~2.5 s a year", _breakdown(2e-4)),
        Scenario("breakdown", "OU, then reversion ends and the spread drifts ~5 s a year", _breakdown(4e-4)),
        Scenario("breakdown_hard", "OU, then reversion ends and the spread drifts ~10 s a year", _breakdown(8e-4)),
    ]
}


def get(name: str) -> Scenario:
    if name not in SCENARIOS:
        raise KeyError(f"unknown scenario {name!r}; available: {sorted(SCENARIOS)}")
    return SCENARIOS[name]


def available() -> list[str]:
    return list(SCENARIOS)
