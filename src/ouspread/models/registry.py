"""Name -> estimator lookup, so the CLI never imports estimators directly.

Register a new estimator here (one line) and it becomes available to every
script and to `python -m ouspread simulate --models yourname`. This is the
only file two people adding different estimators will both touch, so keep the
diff to a single line to avoid merge conflicts.
"""
from __future__ import annotations

from typing import Callable

from .base import Estimator

_REGISTRY: dict[str, Callable[..., Estimator]] = {}


def register(name: str, factory: Callable[..., Estimator]) -> None:
    if name in _REGISTRY:
        raise KeyError(f"estimator {name!r} is already registered")
    _REGISTRY[name] = factory


def create(name: str, **kwargs) -> Estimator:
    if name not in _REGISTRY:
        raise KeyError(f"unknown estimator {name!r}; available: {sorted(_REGISTRY)}")
    return _REGISTRY[name](**kwargs)


def available() -> list[str]:
    return sorted(_REGISTRY)


def _bootstrap() -> None:
    """Import the estimator packages so their module-level register() calls run."""
    from . import kalman, mcmc, mle, particle_filter  # noqa: F401


_bootstrap()
