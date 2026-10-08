# Directions and known traps

Earlier exploratory runs (Oct 2026, a separate scratch codebase) pointed at the
questions below. **Those runs were brief and are not being carried over as
findings** — they were not held to this repo's no-look-ahead engine, validation
checks or significance tests. Treat every line here as a hypothesis to test
properly, not a result to cite.

What *is* worth inheriting is the list of ways this project can fool itself.

## Traps that have already caught us once

**Roll artifacts.** A Sharpe near 0.7 on commodity spreads built from vendor
continuous futures disappeared when the same spreads were rebuilt from
contract-level data. Splice jumps are not tradable and look exactly like mean
reversion. → `validate.no_roll_artifacts`, and `data/pull.py` only.

**Window demeaning.** Subtracting an in-sample mean makes a random walk look
mean-reverting: median apparent half-life around 39 days on a 252-day window.
Any half-life in the 20–50 day range is consistent with no reversion at all.
→ `validate.reverts_more_than_null`, and the `random_walk` scenario as a
permanent null in every simulation table.

**Low power where it matters.** The reversion check detects half-lives up to
about 8 days and is blind past 15 (measured, `tests/test_validate.py`). The
spreads of interest sit at 20–40 days. Passing is strong evidence; failing means
"this window cannot tell", not "there is no reversion".

**Observation noise biases kappa upward.** Bid-ask bounce and non-synchronous
closes make a spread look more reverting than it is. Only a state-space model
separates the two. → the `observation_noise` scenario; `models/kalman/`.

**Fewer trades flatters every metric.** Any gate improves Sharpe and drawdown
by trading less. → the volatility-filter control, rung C in `PLAN.md`.

**A seen window is not a holdout.** 2019–2026 has been looked at. Either find a
genuinely untouched period or state plainly that the holdout is compromised.

## Open questions, roughly by expected value

1. **Does uncertainty change the decision at all?** (Partly answered 2026-10-08: not for the threshold, and a rate gate does not pay on stationary or random-walk spreads; see `DECISIONS.md`.) The payoff surface around
   `m*` is flat, so a better threshold estimate may be worth very little even
   when it is genuinely better. Measure the *sensitivity* of the rate to
   threshold error before investing in better estimation. If the surface is
   flat, that is the paper's most useful finding and it is cheap to establish.

2. **Where does MCMC break?** The grid posterior is exact for this
   two-parameter model, so MH is not needed for the answer — it is the object of
   study. Characterise when an approximate sampler misleads under
   misspecification.

3. **Does a particle filter beat a rolling window?** Only on the break and drift
   scenarios, presumably. If it also wins on `constant`, something is wrong.

4. **Can uncertainty separate OU from a random walk?** The fallback scope, and
   arguably the most honest contribution available. The obstacle is measured
   above.

5. **Where might real reversion actually live?** Processing spreads (crack,
   crush) and calendar spreads have a structural reason to revert, unlike
   statistical equity pairs. Exchange-listed crack contracts (GZ, HOB, RBB, ARE)
   trade as single instruments, which removes multi-leg execution cost — untested
   and cheap to check.

6. **Does gating pay against a spread that breaks down?** Answered in simulation 2026-10-08: yes, if the gate may close open legs and is lenient (`DECISIONS.md`); needs a validation-chosen setting and a holdout.
   (original question:) A random walk can only lose its costs, so a
   gate has almost nothing to save there (`DECISIONS.md`, step 2). Add a scenario where the relationship ends and the spread
   trends, and measure detection delay against loss. This is also the one place a time-varying-kappa filter (the particle
   filter, pointed at kappa instead of s) could earn its place.
7. **How much does the centre cost, and what fixes it?** Centre error is 0.5-1.2x the band and costs ~13% of the return.

## Scope discipline

The grade rewards rigour, out-of-sample validation and reproducibility — not
profit. A carefully measured negative is a good outcome. The failure mode to
avoid is a marginal positive Sharpe that cannot survive questions about roll
construction, demeaning or multiple comparisons.
