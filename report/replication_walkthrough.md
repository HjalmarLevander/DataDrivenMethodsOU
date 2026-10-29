# Reproducing Bertram (2010): a visual walkthrough

Everything below is produced by `make replicate` (`scripts/03_replicate.py`, parameters in `configs/config.yaml`, seed 2010).
Figures are in `results/replication/figures/`, tables in `results/replication/tables/`.

## 1. Data process

The replication uses **simulated data only**: Bertram's results are analytic, so the test is whether paths drawn from his model
behave as his formulas say. Nothing is fitted, and no market data is involved.

1. `configs/config.yaml` fixes the parameters: half-lives 20 and 60 sessions, stationary sd `s = 1`, bands `m` of 0.25-1.5 s, costs `c` of 0.02-1 s.
2. `models.simulate_ou` draws daily paths, and `models.cycle_times` simulates full trading cycles on a fine time grid.
3. `models.expected_cycle_time`, `m_star`, `cycle_time_moments` and `sharpe` evaluate Bertram's quantities.
4. `scripts/03_replicate.py` puts the two side by side and writes the tables and figures.

(The market data pipeline, `scripts/01`-`02` and `src/project/data.py`, feeds only the extension.)

## 2. How we build an OU process

The model is `dX = -kappa X dt + sigma dW`: a pull back toward 0 at speed `kappa`, plus noise of size `sigma`.
Over one step of length `dt` its solution is exact:

`X[t+dt] = phi * X[t] + e`,  `phi = exp(-kappa dt)`,  `e ~ N(0, s^2 (1 - phi^2))`,  `s = sigma / sqrt(2 kappa)`.

So each step shrinks the previous value by `phi` and adds Gaussian noise. There is no approximation error, at any step size.
The half-life `ln 2 / kappa` is how long a deviation takes to halve. We start each path from the stationary distribution `N(0, s^2)`.

![building the OU](../results/replication/figures/F0_building_the_ou.png)

- F0a: shorter half-lives revert faster; all three paths spend most of their time within one `s` (dotted).
- F0b: one daily step is a straight line with slope `phi = 0.966` (half-life 20), plus noise.
- F0c: the long-run distribution is `N(0, s^2)`, as theory says.

## 3. Bertram's strategy on one path

Buy when `X` falls to `-m*`, sell when it rises to `+m*`, pay `c` per round trip.

![strategy](../results/replication/figures/F5_strategy_on_a_path.png)

- F5a: half-life 20, cost 0.1 s, so `m* = 0.54 s` (dashed lines). The rule alternates buys and sells as the path crosses the bands.
- F5b: the realised cumulative P&L tracks the theoretical rate. Our simulation reverses at each band (long and short legs), so it earns twice Bertram's one-sided rate.

## 4. Expected cycle time: theory vs simulation

![theory vs simulation](../results/replication/figures/F6_theory_vs_simulation.png)

- F6a: one cell. The simulated cycle times are widely spread, but their mean (76.1) sits on Bertram's `E[T]` (75.5).
- F6b: all eight cells lie on the 45-degree line.
- F6c: the remaining gap shrinks to zero as the simulation step shrinks.

**Table T1**, simulation step 0.01, 4000 cycles per cell (`m` in units of s, times in sessions):

| half_life | m_over_s | theory | simulated | se | rel_err |
|---|---|---|---|---|---|
| 19.98 | 0.25 | 36.5 | 39.04 | 0.6371 | +7.0% |
| 19.98 | 0.5 | 75.36 | 76.2 | 0.9111 | +1.1% |
| 19.98 | 1 | 172.6 | 176.6 | 1.677 | +2.3% |
| 19.98 | 1.5 | 334.7 | 346.2 | 3.244 | +3.4% |
| 59.75 | 0.25 | 109.2 | 112.1 | 1.815 | +2.7% |
| 59.75 | 0.5 | 225.4 | 229.6 | 2.698 | +1.8% |
| 59.75 | 1 | 516.4 | 523.9 | 5.026 | +1.5% |
| 59.75 | 1.5 | 1001 | 1005 | 9.261 | +0.3% |

**Table T1b**: the small positive gap in T1 comes from checking the barrier at discrete times. A simulated path crosses the
barrier slightly before it is detected, so cycles look longer. The gap disappears as the step shrinks
(half-life 20, `m = 0.25 s`):

| dt | rel_err | se |
|---|---|---|
| 0.04 | +11.1% | 1.8% |
| 0.01 | +2.7% | 1.7% |
| 0.0025 | +2.3% | 1.7% |
| 0.00062 | -1.4% | 1.6% |

## 5. The optimal band

![Bertram figures](../results/replication/figures/F1_F3_bertram.png)

- F1: expected cycle time against the band; dots are simulations.
- F2: net return per session against the band for three costs. The dotted lines mark `m*`, and simulated rates (dots) lie on the curves.
- F3: `m*` against cost for half-lives 20 and 60. The two curves coincide: the optimal band does not depend on the reversion speed.

**Table T2**: `m*` solved three independent ways (units of s):

| c_over_s | foc_root | table | brute_force |
|---|---|---|---|
| 0.02 | 0.3127 | 0.3128 | 0.3128 |
| 0.05 | 0.4268 | 0.4269 | 0.4268 |
| 0.1 | 0.5417 | 0.5416 | 0.5417 |
| 0.2 | 0.6906 | 0.6906 | 0.6906 |
| 0.5 | 0.9643 | 0.9643 | 0.9643 |
| 1 | 1.264 | 1.264 | 1.264 |

## 6. Variance of the cycle time and the Sharpe-optimal band

**Table T3**: the variance comes from Siegert's recursion for OU first-passage moments. Its mean reproduces Bertram's
formula, and its standard deviation matches simulation (step 0.0025):

| half_life | m_over_s | mean_erfi | mean_siegert | sd_siegert | sd_simulated | se_sd |
|---|---|---|---|---|---|---|
| 19.98 | 0.25 | 36.5 | 36.42 | 38.73 | 39.29 | 0.4393 |
| 19.98 | 0.5 | 75.36 | 75.41 | 58.28 | 58.74 | 0.6568 |
| 19.98 | 1 | 172.6 | 172.7 | 105.4 | 104.8 | 1.172 |
| 19.98 | 1.5 | 334.7 | 334.7 | 196.9 | 196.8 | 2.2 |
| 59.75 | 0.25 | 109.2 | 109 | 115.9 | 114.8 | 1.284 |
| 59.75 | 0.5 | 225.4 | 225.6 | 174.3 | 166.9 | 1.866 |
| 59.75 | 1 | 516.4 | 516.5 | 315.4 | 318.9 | 3.565 |
| 59.75 | 1.5 | 1001 | 1001 | 588.9 | 584.3 | 6.532 |

**Table T4**: the band maximising the Sharpe ratio `(mu - rf) / sigma` (half-life 20, `c = 0.1 s`):

| rf_per_session | m_star_sharpe | m_star_return | sharpe_at_optimum |
|---|---|---|---|
| 0 | 0.051 | 0.5416 | 0.1581 |
| 0.0005 | 0.1891 | 0.5416 | 0.1491 |
| 0.001 | 0.2285 | 0.5416 | 0.1417 |
| 0.002 | 0.2877 | 0.5416 | 0.1276 |

![Sharpe](../results/replication/figures/F4_sharpe.png)

With `rf = 0` the cost cancels from the Sharpe ratio and the smallest band wins. With `rf > 0` the optimum is interior and
tighter than the return-maximising band.
