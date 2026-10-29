# Experiments

One folder per person: `experiments/hjalmar/`, etc. Your own space — scratch
scripts, notebooks, half-ideas. Nobody reviews it and nothing here needs to be
clean.

Two rules:

- Nothing in `src/` may import from here. If `src/` needs it, it has graduated
  and belongs in a package with tests.
- Numbers that end up in the paper come from `python -m ouspread simulate` and a
  `results/` directory, not from a notebook cell. Use this space to find the
  question; use the engine to answer it.
