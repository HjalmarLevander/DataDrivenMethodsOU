# Annual fly re-selection: a post-hoc check of "the list went stale"

**Status: post hoc.** Added after seeing the frozen 2018-25 result (the edge fades after 2020). The plan was written and
committed before any code (`report/research_log/DECISIONS.md`, 2026-12-15, commit 42b9458); the 2006-17 validation was
written there before the 2018-25 run (commit dee5c1f). The 2018-25 comparison below was run once. The registered
2018-20 test is unaffected.

## The rule
One rule, nothing else tried. Each January 1 of year Y, rerun the selection test of the frozen list unchanged (pooled
within-year Dickey-Fuller t, p from 200 random-walk paths, select at p < 0.001), with every input cut at Dec 31 of Y-1:
contract years scored, candidate flies (>= 3 contract years) and the liquid delivery months. Year Y's list gates new
entries; open trades in a dropped fly run to their normal exit; an added fly gets the same prior and warm-up as any
fly. Vote, keep, exits, costs, sizing and margin are unchanged. Code: `flies.select.mode: annual`,
`scripts/05_reselect.py`; every year's list: `results/extension/tables/E_selection_by_year.csv`.

## No look-ahead
`tests/test_annual_selection.py`: replacing every price, volume and open interest after the cut with noise leaves the
2008 and 2019 lists unchanged; doing it before the cut changes the list (positive control). With mode fixed, the new
code reproduces the frozen 2018-25 run exactly (431 trades at 40x with stop 2, every day identical, $1,544,159). For
flies scored under both, the annual 2011 and 2018 lists agree with the frozen lists on every in/out decision.

## Validation, 2006-17 (before seeing 2018-25)
| book | list | Sharpe, base cost | Sharpe, +1 tick | max DD |
|---|---|---|---|---|
| MCMC | fixed | 2.20 | 1.45 | 2.1% |
| MCMC | annual | 1.62 | 1.01 | 6.4% |
| MLE | fixed | 1.98 | 1.15 | 2.3% |
| MLE | annual | 1.51 | 0.79 | 6.4% |

The fixed list is in sample for 2006-10, which favours it. But annual also trailed in 2011-17, where neither list had
seen the data (MCMC behind in 5 of 7 years). Lists grew from 69 flies (2006) to 104 (2017); turnover 7% a year.

## 2018-25, run once (10x, base cost; `E_oos_2018-25.csv`)
Windows of the two 2018-25 runs. (Their 2018-20 differs slightly from the standalone registered run, 97 MCMC trades,
because a continuous run can trade fly-years expiring in 2021 during 2020.)

| book | list | 2018-20 Sharpe | 2021-25 Sharpe | 2018-25 Sharpe | 2021-25 bp / trade | 2018-25 final |
|---|---|---|---|---|---|---|
| MCMC | frozen | 1.06 | 0.63 | 0.78 | 3.7 | $1,166,253 |
| MCMC | annual | 1.00 | 0.45 | 0.65 | 5.3 | $1,121,989 |
| MLE | frozen | 0.82 | 0.47 | 0.61 | 3.4 | $1,132,647 |
| MLE | annual | 0.66 | 0.75 | 0.71 | 5.0 | $1,139,148 |

At 40x with stop 2 (the frozen chart's settings) the ranking is the same for MCMC (2018-25 Sharpe 0.64 frozen, 0.47
annual) and both MLE books are near zero (0.14 frozen, -0.04 annual). Lists in 2018-25: 98-108 flies, turnover 2-7%
a year. Trades still open when re-selection dropped their fly were few and lost money: 8 MCMC trades (-$6,700, of which
-$2,900 after the drop) and 12 MLE trades (-$5,000), against $129k and $144k from the kept trades
(`E_dropped_vs_kept.csv`). Per year: `E_yearly_2018-25.csv`; figures: `E_equity_2018-25.png`, `E_equity_2018-25_40x.png`.

## Does a stale list explain the decay?
No, not on this evidence. Refreshing the list every January changes it little (2-7% a year after 2018) and does not
restore the 2018-20 edge: in 2021-25 it lowers the MCMC book's Sharpe (0.63 to 0.45) and raises the MLE book's (0.47 to
0.75), and over 2018-25 the two changes roughly cancel. Per-trade edge falls in both arms, from 9-16 bp in 2018-20 to
3-5 bp in 2021-25, so the decline is in how much the selected flies revert, not in which flies are selected. The
validation sample points the same way: a list chosen once on 2000-10 traded 2011-17 at least as well as one refreshed
annually. One rule was tested; a different refresh could behave differently, but trying more would be a search on the
test period.
