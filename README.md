# DataDrivenMethodsOU

Optimal entry and signal strength for mean-reverting spreads, under parameter
uncertainty. IEOR 4576 course project.

**One-line thesis:** Bertram (2010) derives the optimal entry threshold for an
OU spread assuming the parameters are known. They are not. This project asks
whether modelling that uncertainty changes the decision — and whether it helps.

---

## Where things live

| Directory | What goes in it | Who touches it |
|---|---|---|
| `mission/` | The proposal, the plan, the decisions log. Read this first. | Everyone, rarely |
| `src/ouspread/core/` | OU dynamics + Bertram thresholds. Pure maths, no data. | Nobody, ideally — it's done and tested |
| `src/ouspread/simulate/` | Synthetic worlds with known truth + the study runner | Shared |
| `src/ouspread/models/` | The estimators: `mle/`, `mcmc/`, `particle_filter/`, `kalman/` | **One owner per sub-folder** |
| `src/ouspread/rules/` | Trading rules (z-score, Bertram point, Bertram posterior) | Shared |
| `src/ouspread/backtest/` | Walk-forward engine, metrics, significance tests | Shared, carefully |
| `src/ouspread/data/` | Pulling and building real spreads | One owner |
| `src/ouspread/validate/` | Checks a series must pass before it is trusted | One owner |
| `data/` | Pulled data. Gitignored — regenerate from `data/pull.py` | — |
| `results/` | Past results, one dated folder per run | Append-only |
| `experiments/` | Personal scratch space, one folder each | Yours alone |
| `tests/` | The suite. Run before every push | Everyone |

The dependency direction is strictly downward: `core` depends on nothing,
`models` on `core`, `rules` on `models`, `backtest` on `rules`. If you find
yourself wanting an import that points back up, something is in the wrong place.

---

## Getting started

```bash
pip install -e ".[dev]"
pytest                          # should be all green
python -m ouspread models       # what's implemented, what's a stub
python -m ouspread scenarios    # the synthetic worlds
python -m ouspread simulate --paths 20
```

`simulate` is the main entry point. It runs every
(scenario x model x rule) combination on synthetic data where the truth is
known, and writes a timestamped folder under `results/`.

---

## How to add a model (the common case)

Everything in `models/` implements one interface, so adding an estimator
touches nothing else:

```python
from ouspread.models.base import Estimator, Posterior
from ouspread.models.registry import register

class MyEstimator(Estimator):
    name = "mine"
    def fit(self, y, rng) -> Posterior:
        ...  # y is ONLY past data; return draws of (kappa, s)

register("mine", MyEstimator)
```

It is now available everywhere, including `--models mine`, and the contract
tests in `tests/test_models.py` run against it automatically.

Two things to know before you start:

- **The output is always a `Posterior`** — a bag of draws of `(kappa, s)`.
  Point estimators are not a special case; they return one repeated draw. This
  is what makes "point estimate vs full posterior" a fair comparison instead of
  two code paths.
- **Parameterise by `(kappa, s)`, not `(kappa, sigma)`**, where
  `s = sigma/sqrt(2*kappa)` is the stationary sd. The entry threshold depends on
  `s` and the cost *alone* — `kappa` only rescales time. See
  `mission/derivation_m_star.md`.

---

## The three rules that are not negotiable

1. **No look-ahead.** Estimators see `y[t-window:t]`, never `y[t]`. Execution is
   at `t+1`. The engine enforces this and `tests/test_backtest.py` proves it by
   corrupting the future and checking the past does not move.
2. **Contract-level futures only.** Never vendor "continuous" series. Splice
   jumps look exactly like tradable mean reversion and will manufacture a
   profitable-looking strategy that does not exist. See `src/ouspread/data/pull.py`.
3. **Tune on validation, report once on the holdout.** Log every specification
   you try in `mission/DECISIONS.md`, including the ones that failed.

---

## Status

Working: `core/`, `simulate/`, `rules/`, `backtest/`, `validate/`, and the models `mle/`, `mcmc/grid.py` (exact
2-parameter posterior), `kalman/` (EM point estimate and `grid.py`, the noise-aware 3-parameter posterior),
`particle_filter/`.

Stubs awaiting an owner: `models/mcmc/metropolis.py` (validate it against the exact grids), `data/pull.py`.
Each carries a design and acceptance checklist in its docstring. Findings so far: `mission/DECISIONS.md`.
