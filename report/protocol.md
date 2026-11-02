# Primary protocol and deviations

Recorded 2 November 2026. This implementation follows the supplied project proposal. The user reports that prior holdout access is unknown; no untouched-test claim is made.

| Item | Primary definition |
|---|---|
| Universe | Matched-delivery gasoline `42 RB − CL` and distillate `42 HO − CL`; no new universe selected from test outcomes |
| Eligibility | Positive actual previous-session volume; 252 prior joint settlements; execution lag + 20-session holding limit + 5-session buffer |
| Likelihood | Exact OU transitions conditional on first observation, with actual session gaps |
| Prior | Independent log-half-life uniform on [log 1, log 2000]; log(s/s_dev) normal(0, 1.5²); centre normal(mu_dev, (5 s_dev)²) |
| Prior constants | Development-only medians of eligible fixed-pair window means and standard deviations |
| Inference | Four dispersed MH chains, 2,000 warm-up and 20,000 sampling iterations each; extend once if needed |
| Diagnostics | Rank/folded split R-hat < 1.01; bulk/tail ESS > 400 for parameters and primary-cost boundaries; failed inference abstains |
| Refit | Every five candidate sessions and on candidate changes; common schedule for all policies |
| Gate | MLE candidate and direction, posterior same-side boundary agreement ≥ p0, threshold SD/mean ≤ u0 |
| Validation | p0 ∈ {.80,.90,.95}; u0 ∈ {.25,.50,1}; maximize combined net Sharpe with ≥30 completed trades; fallback (.90,.50) |
| Tie rule | Higher Sharpe, then smaller p0, then smaller u0; deterministic |
| Execution | One bundle per spread; next-session settlement proxy; no reversal or entry on an exit fill day |
| Exits | MLE centre, opposite band and 4s stop frozen at entry signal; timeout 20 sessions; delivery buffer 5 sessions |
| Costs | $0.02/.05/.10/.20 per barrel round trip across both legs; .05 primary; entry/exit each charge half |
| Reporting | 1,000 barrels per verified standard bundle; fixed $100,000 reporting capital; flat days included |
| H3 replay | Identical baseline trades; accepted trades versus random subsets matched for count and entry-depth terciles |
| Independent controls | Deterministic hash thinning and recent/window volatility-cap policies; parameters selected on validation to match the filter's completed count, not its Sharpe |
| Inference on differences | Same non-circular moving blocks for both policies and both spreads; 20 sessions primary, 10/40 sensitivity; annualized Sharpe units |
| Chronology | Development 2010–17; validation 2018–20; test 2021–25, status unresolved |

## Explicit implementation qualifications

1. The posterior plug-in is inadmissible if it proposes a trade already past the common MLE profit target. This restriction avoids a mechanically immediate profitable exit condition and is disclosed as an addition to the submitted text.
2. Missing settlements can delay actual fills beyond a planned timeout/delivery limit. The engine never invents a fill; it records limit breaches. Such results require a data/execution qualification.
3. Positions open at the sample end are marked and carried. Their entry costs, marked open P&L and pending orders are disclosed and reconcile with completed trades. They are not counted as completed validation trades.
4. Boundary-agreement MCSE uses the available diagnostic ESS as an approximation. Near-cutoff flags are reported; this is not an exact indicator-specific MCSE guarantee. ESS/R-hat are necessary diagnostics, not proof of posterior accuracy or model validity.
5. Fixed-centre comparison uses finite-grid quadrature; grid-resolution checks remain necessary for strong calibration claims. Misspecified-OU pseudo-parameter coverage is diagnostic. A random walk has no finite stationary OU threshold.
6. Stationary-initial-density likelihoods, updated/volatility-scaled stops and alternative exploratory models are not the primary protocol. Window, prior-width and stationary-initial-density sensitivities are explicitly labelled.
7. Historical notes claiming untouched validation/test data conflict with notes describing later-period inspection. They remain historical notes. The current access status is unresolved, so no new confirmatory claim is permitted by this protocol.

## Frozen protocol and provenance

Validation writes a grid table, control-selection table and frozen protocol with source/configuration/input hashes. A later run checks those hashes. Changed data, source, priors, seeds or execution settings cannot reuse the same posterior cache silently. Existing frozen selections cannot be replaced automatically.

`specifications.csv` must cite dated vendor/exchange metadata, including the HO/ULSD specification history. The repository does not supply invented specification records or private market data. Settlement fills omit intraday liquidity and spread effects; fixed costs are stress assumptions, not measured execution costs.
