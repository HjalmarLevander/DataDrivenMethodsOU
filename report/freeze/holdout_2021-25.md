# Second holdout, 2021-25: frozen before any run

Written 2026-12-13, before any 2021+ output was produced or seen. Commit this file, then run once. Anything run after
the first look is exploratory and must be labelled as such.

## Why this period exists
The futspread data runs to April 2026 (some series to November 2026). The 2018-20 test window was set before anyone
checked how far the data goes, so 2021+ was never used: no run, no plot, no statistic.

## The rule: exactly the code and config of this commit
- Posterior, entry (vote 0.5), fill (keep 0.8), exit (centre mu, or 2 sessions before first notice), cost
  (2.5 bp per leg per side + 0.5-tick band allowance), whole lots: `configs/config.yaml`, section `flies:`.
- Book: $1M, W = 0.05, gross leverage cap 10x, volume cap 10%, exchange-style (span) margin.
- Flies: the AR(1) filter on contract years up to 2017 (`select.oos_end`), the same list as the 2018-20 test (104 flies).
- Window: fly-years whose front leg expires 2021-01-01 to 2025-12-31 (2026 is excluded: its contract years are incomplete).
- MLE benchmark: identical except the single AR(1) estimate (k = 1.0).

## Commands
```
python -m project.futures.engine --start 2021 --end 2025
python -m project.futures.engine --start 2018 --end 2025
```
The first is the test. The second (2018-25 from one $1M start) is reported for information only.

## Pass criteria (primary = MCMC; MLE reported for information)
1. Sharpe above the -2 SE bound: SE = sqrt((1 + SR^2/2) / 5) at SR = 0, so Sharpe > -0.89.
2. Daily HAC t (lag 21) > 2.
3. Sharpe > 0 at +1 tick per contract per side (`--slip 1`).
4. Zero margin calls under span margin.

MCMC vs MLE: the Sharpe difference with its 90% paired block-bootstrap interval, reported whatever the outcome.

## Known limitations, stated in advance
- Liquid delivery months and the market list were fixed on data up to 2017; markets may have changed since.
- The flies were selected on data up to 2017, 3-8 years before the trades.
- Settlement prices stand in for fills shortly before the close.

## Result
(paste the output here, unedited)
