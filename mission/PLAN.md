# Plan

## The question

Bertram (2010) gives the optimal entry threshold `m*` for an OU spread, assuming
`kappa` and `sigma` are known constants. On a finite estimation window they are
neither known nor constant. Does modelling that uncertainty change the entry
decision, and does the change help?

**Hypothesis.** Conditioning entry on the posterior `p(m* | D)` — entering on a
lower quantile, and refusing to trade when `Std(m*)/Mean(m*)` is high — reduces
drawdowns and false entries relative to a fixed z-score rule and to
point-estimate Bertram thresholds, net of costs.

## The one structural fact everything rests on

`m*` depends on `(kappa, sigma)` only through the stationary sd
`s = sigma/sqrt(2*kappa)`, and on the cost `c`. `kappa` only rescales time.

So uncertainty in `kappa` does **not** move the threshold — it moves expected
trade duration and the achieved rate. Uncertainty in `s` is what moves the
entry. Keep these separate in every result; conflating them is the easiest way
to claim a result that is really about something else.

## The ablation ladder

Each rung adds exactly one thing, so any difference is attributable:

| # | Rung | What it adds |
|---|---|---|
| 0 | z = 2, fixed | the literature benchmark |
| 1 | z = 2, rolling `s` | time-varying scale |
| 2 | Bertram, point estimate | cost awareness |
| 3 | Bertram, NSR(m*) gate | the proposal's gate; dominated in simulation |
| 4 | Bertram, kappa-posterior gate that also closes legs | the reframed contribution: hold only what is credibly mean-reverting |
| 5 | rung 4 with the posterior mean in place of the lower quantile | does the posterior's spread matter, or only its mean? |
| C | **volatility gate, same leniency and exits** | **spreads of different sizes, or it has a free lunch** |

Rung **C is not optional.** A rule that trades less usually shows a better
Sharpe and smaller drawdown for reasons having nothing to do with uncertainty.
Until rung 5 beats a volatility filter matched to the same trade count, the
result is "we traded less", not "uncertainty helped".

## Phases

**Phase 1 — simulation (do this first, in full).**
Known truth, so methods can be *scored* and not merely ranked. Run every model
on all six scenarios. A model that cannot recover parameters when the model is
exactly right has nothing to say about markets. Report Monte Carlo SEs; a Sharpe
gap of 0.1 over 20 paths is noise.

**Phase 2 — estimators.** MCMC validated against the exact grid posterior;
particle filter against rolling windows on the break scenarios; Kalman against
the observation-noise scenario. Each has an acceptance checklist in its module
docstring. Nothing moves to Phase 3 until it passes.

**Phase 3 — real data.** Contract-level futures only. Every series passes
`validate/` before it is backtested. Validation period for all tuning; the
holdout is run **once**, at the end, and whatever it says is what goes in the
paper.

**Phase 4 — write-up.** Six pages. Ledoit–Wolf tests for every headline
comparison, not eyeballed Sharpes.

## Ownership

One owner per `models/` sub-folder, so two people never edit the same file.
`models/registry.py` is the only shared file, and registration is one line.

| Area | Owner |
|---|---|
| `models/mcmc/metropolis.py` | _unassigned_ |
| `models/particle_filter/` | done (bootstrap PF); extend only if gating results ask for it |
| `models/kalman/` | done (EM, and the noise-aware grid posterior `grid.py`) |
| `data/` + `validate/` | _unassigned_ |
| `core/`, `backtest/` | shared, change by PR only |

## The fallback, and why it is not a consolation prize

If no trading edge survives costs, the project pivots to: **can posterior
parameter uncertainty distinguish a true OU process from a random walk?**

This is a real question with a real obstacle, already measured in this repo:
window-demeaning a pure random walk yields a median apparent half-life near 39
days, and the reversion check in `validate/` has essentially no power beyond a
15-day half-life at a 252-day window — precisely the range where the spreads of
interest live. A negative, well-measured answer here is a better paper than a
marginal Sharpe.
