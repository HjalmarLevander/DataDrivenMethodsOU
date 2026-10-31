# Phase 1: reproduction of Bertram (2010)

W. K. Bertram (2010), *Analytic solutions for optimal statistical arbitrage trading*, Physica A 389(11), 2234-2243.

## What the paper states

The spread follows an Ornstein-Uhlenbeck process, `dX = -kappa X dt + sigma dW`, with stationary standard deviation `s = sigma / sqrt(2 kappa)`. The strategy buys at `-m`, sells at `+m`, and waits for the return to `-m`. Bertram derives:

- the expected cycle time, `E[T] = (2 pi / kappa) * erfi(m / (sqrt(2) s))`;
- the variance of the cycle time;
- the expected return per unit time, `(2m - c) / E[T]`, for a round-trip cost `c`;
- the bands that maximise the expected return and the Sharpe ratio.

The return-optimal band has no closed form. It depends on `kappa` and `sigma` only through `s`: `kappa` just rescales time. The paper is analytic and reports no empirical results, so we reproduce it on simulated OU paths. Bertram models the log price as OU; we apply the same formulas to a spread in dollars, as in our proposal. The mathematics is identical; only the units differ.

## What we reproduce

| Result | Output | Evidence |
|---|---|---|
| Expected cycle time | `T1`, `T1b`, figure F1 | Simulated trades (Wiener increments and Euler steps, dt = 0.0001) match the formula within 1.7% in all eight cases. At dt = 0.01 they run about 6% long; from dt = 0.001 they agree within sampling error. |
| Return-optimal band vs cost | `T2`, figure F2 | Three independent solutions agree to 1e-4: the first-order condition `m = c/2 + sqrt(2) s F(m / (sqrt(2) s))` (`F` = Dawson's function), a lookup table, and a brute-force grid. Examples: `m* = 0.31 s` at `c = 0.02 s`, `0.54 s` at `0.1 s`, `1.26 s` at `1 s`. Simulated return rates lie on the theoretical curves. |
| Band independent of `kappa` | figure F3, `tests/test_bertram.py` | The `m*(c)` curves for half-lives 20 and 60 coincide. |
| Variance of the trade length | `T3` | Bertram's eq. (10) against simulated trades; it matches (his Psi is the digamma shifted by psi(1)). The printed equation has two typos: w2(m) for w2(m-bar), sqrt2 x for sqrt2 z. |
| Bertram's Tables 1 and 2 (optimal entry, maximum expected return, maximum Sharpe ratio) | `T4_bertram_table1.csv`, `T5_bertram_table2.csv` | reproduced to every printed digit, with his alpha = 180.967, eta = 0.1538 |
| Bertram's Figures 1-5 | `B1`-`B5` in `results/replication/figures/` | same shapes; his Figure 1 axis is about 3x higher than his own eq. (9) gives |

## Caveats

- Bertram's Figure 1 axis does not match his own eq. (9); his tables and Figures 2-5 do.
- Gatev et al.'s two-standard-deviation rule is used in the project only as a benchmark; their equity results are not replicated.

## Leakage controls (used by the extension)

- Every fit uses only data up to the decision close, and orders fill at the next settlement.
- `tests/test_no_lookahead.py` overwrites the data after several cut points and checks that no earlier decision changes. Injecting a one-day look-ahead makes it fail.
- Only the development period (2010-2017) has been used; the validation and test periods are untouched.

## Extension (in progress, for the proposal resubmission)

`scripts/04_extend.py` propagates the MCMC posterior of `(kappa, s, centre)` into Bertram's bands and compares it with MLE plug-in thresholds and a running-average z = 2 rule, on simulated OU paths and on the gasoline and distillate crack spreads (development period only). Results are preliminary and not part of this reproduction.
