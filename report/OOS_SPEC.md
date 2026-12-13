# Out-of-sample run: frozen specification

Fill every `[DECIDE]`, commit this file together with the code, then run the command once. Record the output below
and change nothing afterwards. Anything run after the first look is exploratory and must be labelled as such.

## What is tested
- **Question.** Does the butterfly strategy, traded from the MCMC posterior, earn out of sample, and does it beat
  the same rule run on the single MLE estimate, when both have the same capital and leverage limit?
- **Period.** 2018-01-01 to 2020-12-31: fly-years whose front leg expires in that window. The window follows the
  earlier validation plan. [DECIDE: confirm the futspread data covers it, without loading prices.]
- **Flies.** The 100 flies selected on 2000-10 (`results/stage2/selection.csv`, AR(1) filter, p < 0.001).
  This is unchanged since Nov 2026.
- **Universe.** Liquid delivery months and first-notice gaps are fixed on data up to 2017 (`universe.CUT`). Only the
  prices are read past 2017 (`universe.DATA_END`, opened by `OOS_CONFIRM=yes`).

## The rule (src/project/futures/live.py, commit [DECIDE: hash])

| setting | value |
|---|---|
| posterior | running-vol OU, 500 MH chains kept through the contract year, earlier years as a 250-session prior |
| entry | ≥ 50% of draws put X beyond Bertram's band; band cost = 2.5 bp/leg/side + 0.5 tick slippage allowance |
| fill | next close, only if ≥ 80% of the signal-day edge is still there |
| exit | X back at the centre μ (frozen at the signal), checked at a close, traded at the next; no time cap; last session kept (2 before first notice) |
| sizing | W = 0.05 of the max book per trade: min(W × lev × equity, free notional), ≤ 10% of the thinnest leg's volume |
| leverage | [DECIDE] × gross notional / equity |
| margin | [DECIDE] maintenance margin per $ of notional (or none) |
| cost | 2.5 bp of each leg's notional per side; no extra slippage charged |
| MLE benchmark | identical, except the band and target come from the single AR(1) MLE (vote is all or nothing) |

## Command
```
cd ~/DataDrivenMethodsOU
git log -1
OOS_CONFIRM=yes PYTHONPATH=$HOME/DataDrivenMethodInFinance:src .venv/bin/python -m project.futures.live --period oos --method both --lev [DECIDE] [--margin DECIDE] -v 1
```

## Reported regardless of outcome
- For each of MCMC and MLE: trades, Sharpe, return per year, max drawdown with dates, worst day, peak leverage,
  per-notional drawdown d*, breaking leverage, worst single trades, margin calls.
- MCMC − MLE Sharpe with its 90% paired block-bootstrap interval.

## Success criteria (decide before running)
- [DECIDE] Strategy: e.g. MCMC Sharpe > 0, or > 0.5.
- [DECIDE] MCMC vs MLE: e.g. MCMC − MLE > 0, and whether the interval must exclude 0.

## Known limitations, stated in advance
- Settlement prices stand in for fills about 5 minutes before the close.
- Fly-years enter the universe only if their legs become liquid and they last ≥ 60 sessions. This is decided on
  the whole contract year, a mild survivorship effect.
- The no-cap exit and the 0.5-tick allowance were chosen on 2011-17, so 2011-17 results are validation, not test.
- The flies were selected on 2000-10 only; 2011-17 information is not used to choose them.

## Result
(paste the output here, unedited)
