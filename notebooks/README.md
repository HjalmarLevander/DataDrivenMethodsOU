# Experiments

One folder per person: `notebooks/hjalmar/`, etc. Your own space — scratch
scripts, notebooks, half-ideas. Nobody reviews it and nothing here needs to be
clean.

**These folders are gitignored.** They live on your own machine only, so cloning
this repo gives you an empty `notebooks/`. That is deliberate: exploratory work is
a research notebook, not a deliverable, and it was costing us marks on repository
structure. Nothing in the graded pipeline reads from here.

Two rules:

- Nothing in `src/` may import from here. If `src/` needs it, it has graduated
  and belongs in a package with tests.
- Numbers that end up in the paper come from `python -m ouspread simulate` and a
  `results/` directory, not from a notebook cell. Use this space to find the
  question; use the engine to answer it.
