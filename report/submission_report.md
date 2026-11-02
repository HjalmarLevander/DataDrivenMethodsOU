# When should we trust a mean-reversion signal?

**Calibrated uncertainty-aware entry for fixed-contract commodity futures spreads**

Jay Patel (jnp2168) and Hjalmar Levander (hdl2117) | IEOR 4576 | 2 November 2026

**Evidence status:** the analytical replication and software verification are available. Current-run evidence is indexed in [evidence.md](evidence.md). Full calibration and empirical conclusions must be supported by the corresponding manifests. Licensed raw data was unavailable in the integration environment, and prior holdout access is unresolved. This report therefore does not claim a profitable strategy or an untouched out-of-sample result.

## Abstract

An optimal trading threshold conditional on known parameters can become an unstable decision when those parameters are estimated. We reproduce Bertram's OU first-passage calculations and numerical example tables, then implement joint Bayesian inference for the spread centre, reversion speed and stationary scale. Posterior draws induce distributions over the cost-dependent entry threshold and both entry boundaries. A direction-specific filter accepts an MLE entry only when posterior boundary agreement is sufficiently high and threshold uncertainty sufficiently low. Calibration simulations separate statistical reliability from economic performance. Fixed-contract crack-spread backtests, matched replay and independently running controls are designed to distinguish uncertainty information from participation and entry-depth effects. The implementation is available; evidence-dependent claims remain restricted to saved, verifiable runs.

## Research question and contribution

Does uncertainty in a first-passage boundary help select better trades after costs, beyond simply trading less? H1 concerns 90% interval coverage and its deterioration under weak reversion or misspecification. H2 concerns net performance and stop/timeout rates. H3 asks whether any benefit survives activity, entry-depth and volatility controls. Negative or imprecise findings are informative outcomes.

Bertram derives trade-duration and return moments under OU dynamics and considers expected-return and Sharpe objectives. The published paper includes an ANZ securities illustration. Our replication evaluates formulas and numerical tables with supplied parameters; reconstructing that original price series is outside the evidence delivered here. [Bertram (2010)](https://www.sciencedirect.com/science/article/pii/S0378437110001019).

Pairs trading and Bayesian uncertainty are established topics. Gatev et al. study normalized-price pair selection and trading; our two-standard-deviation benchmark is inspired by that tradition, rather than a replication of its equity-selection procedure. [Gatev et al. (2006)](https://academic.oup.com/rfs/article-abstract/19/3/797/1646694). Ardia et al. connect uncertainty in estimated stable stock-price ratios with trading risk and return. [Ardia et al. (2016)](https://www.mdpi.com/2225-1146/4/1/14). Altay et al. study pairs trading with an unobserved Markov-modulated drift. [Altay et al.](https://arxiv.org/abs/1704.06697). Quadros et al. use a conditional hedge-ratio distribution to confirm cointegration-based signals. [Quadros et al. (2026)](https://www.tandfonline.com/doi/full/10.1080/14697688.2026.2644357).

Our proposed contribution is narrower: calibration of uncertainty in an optimal, cost-dependent first-passage boundary with an unknown centre, applied to fixed-contract commodity trades and evaluated against selection-effect controls. These experiments could support a contribution; the existence of Bayesian code alone does not establish novelty or economic value.

## Data and tradable variables

The proposed sample is 2010–2025 WRDS/Refinitiv Datastream futures. For each common delivery month M, construct gasoline S_G = 42 RB − CL and distillate S_D = 42 HO − CL in USD/barrel. A verified standard product-versus-crude bundle represents 1,000 barrels. This is a physical-volume hedge, not necessarily dollar-neutral.

When flat, choose the nearest common delivery month with positive volume in both legs in the immediately preceding common session, 252 prior joint settlements and sufficient remaining life. Keep the same pair until exit. Never calculate trading gains across a stitched contract change. Retain valid negative prices, remove exact duplicates, reject conflicting duplicates, flag stale observations, and do not forward-fill missing prices. Use the earliest available verified notice/delivery/last-trade deadline; exclude and log missing deadlines.

Dated quote units and contract multipliers must be verified against vendor/exchange metadata. The code emits coverage, quality and exclusion tables and blocks market evaluation if specification verification is incomplete. The raw cache was unavailable locally during integration, so coverage counts, unit verification and empirical outcomes are not filled with invented values.

## Analytical replication

The replication simulates Wiener increments and fine Euler steps, compares cycle-time moments with simulated trades, checks time-step convergence, solves the expected-return band by three methods, and compares the published numerical example tables. The mean and variance return rates are renewal-reward limits, not reciprocal-duration moment identities.

The supplied example parameters alpha = 180.9670 and eta = 0.1538 give optimal entry −0.0047152 and expected return rate 0.49236 at cost 0.001, matching the printed precision. The full tables and simulation uncertainty are in [the walkthrough](replication_walkthrough.md) and `results/replication/tables/`. Repository figure identifiers B1–B5 are local analytical illustrations, not a claimed mapping to published figure numbers.

## Joint inference and boundary uncertainty

For one fixed pair, dS = −kappa(S−mu)dt + sigma dW, with stationary scale s = sigma/sqrt(2 kappa). The transition mean over an observed session gap delta is mu + exp(−kappa delta)(S−mu); transition variance is s²(1−exp(−2 kappa delta)). Primary inference conditions on the first observation.

Both MLE and MH use the same trailing 252 observations and half-life support [1,2000]. Proper independent priors are uniform log-half-life, normal log(s/s_dev) with SD 1.5, and normal centre with mean mu_dev and SD 5s_dev. Development-only window medians fix mu_dev and s_dev before later-period evaluation. Four dispersed chains adapt during warm-up only. Rank/folded split R-hat below 1.01 and bulk/tail ESS above 400 are required for parameters and primary-cost boundaries. Failed inference extends once, then abstains. Independent quadrature tests check selected synthetic cases.

The idealized symmetric-cycle profit is 2m−c and expected cycle time is (2 pi/kappa) erfi(m/(sqrt(2)s)). Its optimal half-width m* depends on s and c; kappa separately controls passage time. The solver falls back to an exact root outside its interpolation domain. Mapping joint draws through m* gives the complete lower/upper boundary distributions mu−m* and mu+m*. A practical two-sided backtest with daily fills, stops and timeouts is an adaptation; the idealized formula does not prove its optimality.

## Trading rule and common execution

The baseline proposes q = −sign(S−mu_MLE) when |S−mu_MLE| ≥ m*_MLE. The full filter preserves that candidate and direction, requires same-side posterior boundary agreement p ≥ p0 and threshold SD/mean U ≤ u0, and requires convergence. Agreement is not a probability of profit. Posterior medians define a plug-in ablation; a two-standard-deviation rule provides another benchmark.

All policies share fixed-pair eligibility, one bundle per spread, lagged settlement fills and frozen MLE exits. Freeze the MLE centre, opposite target and 4s adverse stop at the entry signal. Order timeout/delivery exits in advance of the 20-session cap and five-session buffer. Do not enter on an exit fill day. Charge half the round-trip cost at each fill; stress costs 0.02/0.05/0.10/0.20 USD/barrel, with 0.05 primary, and one additional execution session.

Terminal positions remain marked and disclosed. Daily P&L equals completed net trades plus marked open P&L, including entry costs. Missing settlements can delay fills; any holding or delivery breach is reported. The explicit plug-in admissibility rule, approximate cutoff MCSE and other qualifications are recorded in [protocol.md](protocol.md).

## Validation and economic inference

Develop on 2010–17; select on 2018–20. Choose p0 from {.80,.90,.95} and u0 from {.25,.50,1.00} by combined validation net Sharpe, requiring 30 completed trades across both spreads. Deterministic ties use smaller p0 then u0. If no candidate qualifies, retain (.90,.50) and report insufficient evidence. Freeze the configuration and code/data identities.

Replay the baseline's identical contracts, fills and exits, and compare accepted trades with random baseline subsets matched for count and entry-depth terciles. This is a diagnostic counterfactual; skipping a trade would free capital for others. Separately run hash-thinned participation and volatility-cap controls, selecting their settings on validation by proximity to the filter's completed trade count. Report remaining activity/exposure differences.

Report net dollar P&L, annualized mean/volatility on fixed $100,000 reporting capital, annualized Sharpe, drawdown from initial zero equity, win rate, durations, activity, costs and exit reasons. These are not margin returns. Use common dates and synchronized, non-circular 20-session moving blocks for differences in P&L and annualized Sharpe, with 10/40-session sensitivity. Resample both spreads together to retain their shared crude-oil exposure. Wide intervals or few trades imply inconclusive evidence.

## Calibration, robustness and current findings

The H1 design crosses half-lives 5/20/60, windows 126/252/504 and scales 5/2 USD/barrel, with at least 500 paths per core cell. Compare joint and fixed-centre intervals for kappa, s, mu, m* and both boundaries; preserve widths, errors and failures. Random-walk stress reports spurious entry acceptance rather than coverage of a nonexistent stationary threshold. Jumps/drift are misspecification diagnostics. Prior-width, window and stationary-initial-density sensitivities are explicit alternatives.

The current reproducibility package distinguishes a synthetic execution check, reduced calibration verification and a complete H1 design in its manifests. A single-path coverage indicator cannot establish nominal coverage. Historical logs report a larger study, but the full path artifacts/configuration were not tracked and cannot be attributed to the current code automatically. See [evidence.md](evidence.md) for the exact completed runs.

No new empirical H2/H3 finding is asserted without licensed data and complete result files. Historical futures explorations do not establish that all futures prices are martingales under the physical measure; pricing-measure arguments alone cannot settle predictability in this trading experiment.

## Limitations and conclusion

OU correctness, posterior calibration and economic profitability are separate questions. Weak reversion can leave the centre and stationary scale poorly identified; proper priors and convergence checks do not prove the model true. Settlement fills, stale prices, dated specifications, sparse eligible overlap and transaction costs limit external validity. Two spreads sharing CL offer limited independent evidence.

Prior access to 2021–25 outcomes remains unresolved. Consequently the present package supports replication, transparent method implementation and explicitly scoped verification; it does not support an untouched-holdout confirmation or guaranteed improvement. A defensible research result may be negative or inconclusive. Submission claims should follow the evidence index, not the desired sign of a result.

## Reproducibility

Install `pip install -e '.[dev]'`, then run `make test`, `make replicate`, `make smoke`, and `make report`. With verified licensed inputs, run full calibration, validation, market comparison and the sensitivity driver described in the README. Each run stores its configuration, seeds, source/input fingerprints, ledgers, diagnostics and output hashes. Source belongs in `src/project`; scripts 01–04 orchestrate it and notebooks remain exploratory.
