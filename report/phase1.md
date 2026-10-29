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
| Expected cycle time | `T1`, `T1b`, figure F1 | Simulated cycles match the formula. The small excess at step 0.01 comes from checking the barrier at discrete times, and shrinks with the step: +11% at 0.04, -1.4% ± 1.6% at 0.0006. |
| Return-optimal band vs cost | `T2`, figure F2 | Three independent solutions agree to 1e-4: the first-order condition `m = c/2 + sqrt(2) s F(m / (sqrt(2) s))` (`F` = Dawson's function), a lookup table, and a brute-force grid. Examples: `m* = 0.31 s` at `c = 0.02 s`, `0.54 s` at `0.1 s`, `1.26 s` at `1 s`. Simulated return rates lie on the theoretical curves. |
| Band independent of `kappa` | figure F3, `tests/test_bertram.py` | The `m*(c)` curves for half-lives 20 and 60 coincide. |
| Variance of the cycle time | `T3` | Computed by Siegert's recursion for OU first-passage moments, not transcribed from the paper. Its mean reproduces Bertram's `E[T]` to 0.3%, and its standard deviation matches simulated cycles (e.g. 58.3 vs 58.7 sessions at half-life 20, `m = 0.5 s`). |
| Sharpe-optimal band | `T4`, figure F4 | Sharpe ratio `(mu - rf) / sigma`, with `mu = (2m - c) / E[T]` and `sigma^2 = (2m - c)^2 Var[T] / E[T]^3`. With `rf = 0` the cost cancels and the optimum is the smallest band. With `rf > 0` the optimum is interior and tighter than the return-optimal band (0.19-0.29 s vs 0.54 s at `c = 0.1 s`). |

## Caveats

- The variance and the Sharpe objective were computed independently and checked by simulation. They have not been compared line by line with the paper's closed forms.
- Gatev et al.'s two-standard-deviation rule is used in the project only as a benchmark; their equity results are not replicated.

## Leakage controls (used by the extension)

- Every fit uses only data up to the decision close, and orders fill at the next settlement.
- `tests/test_no_lookahead.py` overwrites the data after several cut points and checks that no earlier decision changes. Injecting a one-day look-ahead makes it fail.
- Only the development period (2010-2017) has been used; the validation and test periods are untouched.

## Extension (in progress, for the proposal resubmission)

`scripts/04_extend.py` propagates the MCMC posterior of `(kappa, s, centre)` into Bertram's bands and compares it with MLE plug-in thresholds and a running-average z = 2 rule, on simulated OU paths and on the gasoline and distillate crack spreads (development period only). Results are preliminary and not part of this reproduction.
