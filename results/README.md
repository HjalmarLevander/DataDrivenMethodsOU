# Results

One directory per run: `<timestamp>_<label>/`, written by
`python -m ouspread simulate`. Each contains `rows.csv` (per-path, not
pre-averaged, so outliers stay findable), `summary.csv` (aggregated with Monte
Carlo standard errors) and `config.json` (full config plus argv, so the run
reproduces from its own output).

Append-only. Do not edit or delete a result directory — if a run was wrong, add
a new one and note why in `mission/DECISIONS.md`.

Run directories are gitignored by default. Commit one deliberately
(`git add -f results/<dir>`) when a paper figure or claim depends on it, so the
repository carries exactly the evidence the write-up cites and nothing else.
