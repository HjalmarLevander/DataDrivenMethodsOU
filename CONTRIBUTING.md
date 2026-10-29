# Contributing

## Before you push

```bash
pytest
```

Green suite, every time. `tests/test_backtest.py` contains the no-look-ahead
proof; if it fails, stop and fix it before anything else.

## Branching

One branch per area, named `area/what` — `mcmc/adaptive-proposal`,
`pf/bootstrap`. PRs into `main`. Small and frequent beats one large merge.

Keep to your own `models/` sub-folder. `models/registry.py` is the only file two
people will both touch, and registration is one line, so conflicts there are
trivial. Changes to `core/` or `backtest/` affect everyone's numbers — PR with a
reviewer, never a direct push.

## Adding a model

1. Make a sub-package under `src/ouspread/models/`.
2. Subclass `Estimator` (or `SequentialEstimator` for filters).
3. `register("yourname", YourClass)` at module level.
4. Write `tests/test_yourname.py` against the acceptance checklist in your
   module docstring.
5. `python -m ouspread simulate --models yourname` to see it against the others.

## Writing results down

A number that is not in a `results/<timestamp>_<label>/` directory does not
exist. The CLI writes config and rows automatically — use it rather than a
notebook loop, so a reviewer can reproduce the run from its own output.

Anything you tried and abandoned goes in `report/research_log/DECISIONS.md`. Unlogged
attempts are how specification search happens by accident.

## Scratch work

`experiments/<yourname>/` is yours. Nobody reviews it and nothing there is
expected to be clean. When something graduates, move it into a package with
tests.

## Style

Docstrings explain *why*, not *what* — the signature already says what. If a
constant or threshold was chosen for a reason, write the reason next to it.
