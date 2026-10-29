# Phase 1: reproduction of Bertram (2010)

**What Bertram states.**
- For an OU spread traded from -m to +m and back, the expected cycle time is E[T](m) = (2 pi / kappa) erfi(m / (sqrt2 s)).
- The return per unit time is (2m - c) / E[T](m).
- The optimal band m* solves a one-variable maximisation with no closed form.
- m* depends on the OU parameters only through the stationary sd s, and on the cost c; kappa only rescales time.

**What we reproduce.**
1. *Cycle time* (T1, F1). Simulated full cycles match the formula within 0.3-7% at step 0.01. The residual excess comes from checking the barrier at discrete times: the simulated path crosses slightly before it is detected. It shrinks as the step shrinks and reaches -1.4% +- 1.6% at step 0.0006 (T1b), so the formula holds.
2. *Optimal band vs cost* (T2, F2). The first-order condition m* = c/2 + sqrt2 s F(m* / (sqrt2 s)) (F = Dawson's function), a lookup table and a brute-force grid agree to 1e-4 for c/s from 0.02 to 1. Examples: m* = 0.31 s at c = 0.02 s, 0.54 s at 0.1 s, 1.26 s at 1 s. F2 shows simulated return rates lying on the theoretical curves.
3. *m* is independent of kappa* (F3, tests). The m*(c) curves for half-lives 20 and 60 coincide.

4. *Variance of the cycle time and the Sharpe objective* (T3, T4, F4). We compute the variance by Siegert's recursion for OU first-passage moments rather than transcribing Bertram's closed form, which we could not consult. The recursion's mean reproduces his E[T] formula to within 0.3%, and its standard deviation matches simulated cycles (e.g. 58.3 vs 58.7 sessions at half-life 20, m = 0.5 s). Bertram's Sharpe ratio, (mu - rf) / sigma with mu = (2m - c)/E[T] and sigma^2 = (2m - c)^2 Var[T]/E[T]^3, then gives the Sharpe-optimal band. With rf = 0 the cost cancels and the optimum runs to the smallest band (0.05 s at c = 0.1 s). With rf > 0 it is interior and narrower than the return-maximising band (0.19-0.29 s vs 0.54 s for rf = 0.0005-0.002 per session). Checking the variance against Bertram's own expression is still open.

**Extension in progress** (`scripts/04_extend.py`; details and the pre-registered research log in the companion repo).
- *The model.* We do not plug point estimates into Bertram's formula. We sample the joint posterior of (kappa, s, centre) and push every draw through m*, giving a distribution of entry boundaries. A gate enters only when the posterior agrees on the side of the boundary.
- *Simulated OU, first results (A_simulated.csv; P&L per 1000 sessions, in units of s, at the cracks' cost level):*
  - Bertram's rule beats the running-average z = 2 rule by 2-3x at half-lives up to 20 sessions.
  - The posterior plug-in matches or beats the MLE. At half-life 60 it earns 5.5 against the MLE's 4.0, and at the higher cost +1.1 against -0.8, because the MLE overstates reversion on short windows.
  - The strict posterior gate rarely opens beyond half-life 5.
- *Crack spreads, development period 2010-17 (B_crack_dev.csv): preliminary.* One bundle at a time across contracts, daily P&L by date,
  $0.05/bbl round trip. Net totals in $/bbl (Sharpe):

  | Spread | MLE Bertram | z = 2 | MCMC plug-in | MCMC gate |
  |---|---|---|---|---|
  | Gasoline | -49 (-0.48) | -42 (-0.52) | -28 (-0.25) | -26 (-0.36) |
  | Distillate | +21 (+0.25) | -7 (-0.13) | -19 (-0.22) | +12 (+0.24) |

  No method is consistently ahead. The research log (report/research_log/DECISIONS.md) finds no tradable reversion in
  fixed-delivery futures; the final paper reports that alongside the posterior-calibration results.

**Leakage and bias controls.**
- Every fit uses only the trailing window ending at the decision close.
- Signals fill at the next settlement.
- Eligibility uses yesterday's volume and past settlements only.
- Imputed first-notice gaps are learned from development-period contracts.
- `tests/test_no_lookahead.py` overwrites the data after several cut points and asserts that every earlier fit and all earlier P&L are unchanged. Injecting a one-day lookahead makes it fail.
- Only development data (2010-17) is used; validation (2018-20) and test (2021-25) are untouched.
- The research log records every specification tried, including the 42-cell gate grid behind the "band" result (reality-check p = 0.19), so the extension's eventual validation run is a single, pre-registered test.
