# Expectations, written before any 2011-17 run under this protocol (2026-12-12)

The configuration is in `config_frozen.yaml`. Every criterion below is fixed now and is applied to the 2011-17
validation run and to the 2018+ run.

## Expected Sharpe

- **Anchor: the walk-forward 2000-10 Sharpe from the Dec 7 bias audit.** MCMC 0.76 (primary); MLE 0.59 (benchmark).
  - Disclosed mismatch: that audit's rule differs from the frozen rule (70% vote and a half-life floor, fill at t+1
    regardless, 1 lot). The engine has no walk-forward mode, so the frozen rule's own walk-forward Sharpe isn't
    available.
  - The frozen rule's 2000-10 Sharpe (2.29 MCMC / 2.06 MLE) uses in-sample fly selection and is **not** used as the
    anchor.
- **Deflation** (Bailey and López de Prado):
  - Formula: SR0 = sqrt(V) [(1 − γ) Φ⁻¹(1 − 1/N) + γ Φ⁻¹(1 − 1/(N e))], with V = (1 + SR²/2) / 11 years, the variance
    of a Sharpe estimate.
  - N = real-data configurations in `trial_log.csv`: **166**. Sensitivity: N − 80 = 86, N + 70 = 236.
- **Standard errors:** sqrt((1 + SR²/2) / T), with T = 7 years (2011-17) and T = 3 years (2018-20).

| | N | SR0 | expected (WF − SR0) | ±1 SE, 2011-17 | ±2 SE, 2011-17 | ±1 SE, 2018-20 | ±2 SE, 2018-20 |
|---|---|---|---|---|---|---|---|
| MCMC | 86 | 0.85 | −0.09 | [−0.47, +0.29] | [−0.85, +0.67] | [−0.67, +0.49] | [−1.25, +1.07] |
| MCMC | **166** | 0.93 | **−0.17** | [−0.55, +0.21] | **[−0.93, +0.59]** | [−0.75, +0.41] | **[−1.33, +0.99]** |
| MCMC | 236 | 0.96 | −0.20 | [−0.58, +0.18] | [−0.96, +0.56] | [−0.78, +0.38] | [−1.36, +0.96] |
| MLE | 166 | 0.88 | −0.29 | [−0.67, +0.09] | [−1.05, +0.47] | [−0.87, +0.29] | [−1.45, +0.87] |

The SEs above are computed at max(expected, 0) = 0, so they are 0.38 (7 years) and 0.58 (3 years).

**How to read this:**
- The deflation treats all N configurations as independent attempts with no edge. They aren't: most are close
  variants of one strategy, so the effective N is far smaller, and these numbers are a **floor**, not a central guess.
- Even so, the honest summary is: once the selection effort is accounted for, the walk-forward evidence alone cannot
  separate the strategy from luck at the 2000-10 sample size. DSR probability: 0.31 (MCMC) and 0.18 (MLE) at N = 166.

## Pass criteria (primary, MCMC); each is pass / fail, all reported

1. **Sharpe above the −2 SE bound:** 2011-17 Sharpe > −0.93; 2018-20 Sharpe > −1.33.
   - Given the floor above, this bound is weak. It mainly rules out a clearly broken strategy.
2. **Daily HAC t > 2:** the t of the mean daily return with Newey-West SEs (lag 21) on the book's daily returns.
   - Over 7 years this needs a Sharpe of about 0.75; over 3 years about 1.15. This is the binding criterion.
3. **Net edge > 0 at +1 tick per leg per side:** mean net bp/trade > 0, and book Sharpe > 0, after re-pricing at one
   extra tick per contract per side.

The benchmark (MLE) is evaluated on the same three criteria, for information.

## MCMC vs MLE (pre-registered)

- **Equivalence, TOST at ±3 bp/trade:**
  - Difference = book-level mean net bp/trade, MCMC − MLE, with a two-way clustered SE (entry week × commodity).
  - "Equivalent" if the 90% CI lies inside [−3, +3]. "MCMC better" if the CI lies above 0. "MLE better" if it lies
    below 0. Otherwise inconclusive.
- **Timing prediction (matched pairs):**
  - Pairs = same fly-year and side, overlapping holding windows.
  - Prediction: MCMC-later pairs have a mean P&L difference > 0 (CI above 0), and same-day pairs ≈ 0 (CI includes 0).
  - The all-pairs mean difference is reported with two-way clustered t and the block-bootstrap CI.

## Inference

- Book: daily HAC t (lag 21) and a 20-session moving-block bootstrap (2,000 draws, 90% CI) of daily returns.
- Trades: two-way clustered SEs and the block bootstrap over entry dates. **Per-trade naive t is descriptive only.**
- Effective N reported for every trade group.

## Also reported, regardless of outcome

- Sector split (livestock, grains, softs, metals, energy, dairy): P&L share and Sharpe. Every headline number is also
  shown **excluding dairy**.
- By year; drawdowns (max, top 5, longest underwater, worst day / month / trades); peak leverage and breaking leverage
  at 2 / 5 / 10% margin.
- The fly table, with the cross-period rank correlation against 2000-10; cost sensitivity at 0 / 0.5 / 1 / 2 / 3 ticks
  per leg, with breakevens.

## What would change the plan

**Nothing,** after a 2011-17 run. If a bug is found: stop, document it, and ask. The 2018+ run uses this file and
`config_frozen.yaml` unchanged.

## Addendum (2026-12-13, before anyone looked at 2018+ output)

- **Primary 2018+ run:** the same AR(1) selection rule refit on all contract years <= 2017 (rule B, 104 flies), whole
  lots, vote 0.5 / k 1.0. Judged by the three pass criteria above.
- **Secondary:** the 2000-10 list (100 flies, fractional lots), already run on Dec 12 and not yet looked at.
- The expected-Sharpe bands are unchanged. The trial count rises by the D / double-filter / whole-lot runs; that is
  inside the N - 80 / N + 70 sensitivity rows.
- **Margin (primary 2018+ run only, `--margin 0.10`):** maintenance margin = 10% of gross notional, the
  professor's rule at 10x. Checked at every close; a breach is a margin call and the engine force-cuts every position
  pro rata at that close, so the cost is inside the reported P&L.
  - **Criterion 4 (pass / fail): zero margin calls** in 2018-20, for MCMC (primary) and MLE (benchmark).
  - Always reported: number and dates of calls, peak margin used as % of equity (how close it came), peak gross
    leverage, the breaking-leverage table (wiped out / 2 / 5 / 10% margin), max drawdown and worst day.
  - Not checked on 2000-17 before the run, by choice: the margin result is seen for the first time out of sample.

## Addendum (2026-12-13 pm, after the primary run reported 8 calls under the 10%-of-gross rule; nothing else seen)

- Criterion 4 (zero calls at 10% of gross) is kept and reported as failed.
- **Criterion 4b, post hoc:** zero calls under an exchange-style margin (`--span 1`: per fly, the 99% two-session
  move; initial 1.1 x maintenance), plus peak margin used as % of equity. Run as `runs/oos_B_span`.
- Engine fix in the same change: new trades are sized net of their entry cost. On 2000-17 the span margin gave
  0 calls and a peak margin use of about 5% of equity.
