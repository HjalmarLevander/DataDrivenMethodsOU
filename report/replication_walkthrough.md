> Scope: this document covers the analytical/numerical replication. The proposed Bayesian extension and its evidence status are in [submission_report.md](submission_report.md) and [evidence.md](evidence.md). The published article includes an ANZ market illustration; we reproduce supplied-parameter formulas and tables, not the ANZ source price series. [Published paper](https://www.sciencedirect.com/science/article/pii/S0378437110001019).

# Bertram (2010) Replication

The idea behind Bertram is that we can mathematically derive the best time to trade a process that follows an Ornstein-Uhlenbeck (OU) process. 

The initial setup is a stochastic mean-reverting process.
Here we say 

$$p_t = e^{X_t}, X_{t_0} = x_0$$

where $X_t$ satisfies the process

$$dX_t = - \alpha X_t dt + \eta dW_t$$

where $\alpha, \eta > 0$ and $W_t$ is a Wiener process.


# OU Replication

We begin the work by replicating the OU process. In Bertram's paper, all variables are known and constant, which makes the replication quite simple. All we need is a Brownian motion. To simulate that we are essentially doing

```python
import numpy as np

def brownian(T, w0=0.0, dt=1e-2, rng=None):
    rng = rng or np.random.default_rng()
    dW = rng.normal(0.0, np.sqrt(dt), int(T / dt))
    return w0 + np.concatenate([[0.0], np.cumsum(dW)])
```

With the given Brownian motion we are then able to run the OU process by predefining our parameters $\alpha, \eta$.

```python
def ou_from_brownian(W, alpha, eta, x0=0.0, dt=1e-2):
    x = np.empty(len(W))
    x[0] = x0
    for t in range(1, len(W)):
        x[t] = x[t - 1] - alpha * x[t - 1] * dt + eta * (W[t] - W[t - 1])
    return x
```

(Both functions are in `src/project/models.py`.) Every simulation in the replication is built this way: Wiener increments
$dW \sim N(0, dt)$ followed by an Euler step, with $dt = 0.0001$ sessions. The step has to be small, because the Euler step
treats the pull back to the mean as constant over the step. With $dt = 0.01$ the simulated trades come out about 6% too long,
and from $dt = 0.001$ down they match Bertram's formula (Table T1b).

Running this for multiple $\alpha, \eta$ gives us the simulations below.

![OU paths for a grid of alpha and eta](../results/replication/figures/F7_ou_alpha_nu_grid.png)

*Figure F7. One Brownian path $W$ drives every curve, so only the parameters differ. Left to right, $\eta$ grows: the swings
widen. Within a panel, $\alpha$ grows from blue to green: the pull back to zero is stronger, so deviations die out faster
(half-lives 69, 20 and 5 sessions).*


# Trade length: mean and variance

Bertram does all of his math in rescaled units, which is where the bars come from. With $Y_t = X_t\sqrt{2\alpha}/\eta$ and $\tau = \alpha t$ the process becomes $dY_\tau = -Y_\tau d\tau + \sqrt2\, dW_\tau$, the same for every $\alpha$ and $\eta$.
The levels become

$$\bar{a} = a\,\frac{\sqrt{2\alpha}}{\eta}, \qquad \bar{m} = m\,\frac{\sqrt{2\alpha}}{\eta},$$

so he only has to solve the problem once, and to get back to real units we multiply the levels back out and divide the
times by $\alpha$.

The trade is: we buy at $a$, sell at $m$, and then wait for the process to come back down to $a$. So one full trade is
$T = T_1 + T_2$, the time to go up plus the time to come back. Bertram shows the expected trade length is

$$
\mathbb{E}[T] = \pi \left(\operatorname{Erfi}\left(\bar{m} / \sqrt{2}\right) - \operatorname{Erfi}\left(\bar{a} / \sqrt{2}\right)\right)
$$

where Erfi is the imaginary error function, $\operatorname{Erfi}(x) = \frac{2}{\sqrt{\pi}} \int_0^x e^{t^2}\,dt$. It can be imported from `scipy.special`.

He also shows that

$$\mathbb{V}[T] = w_1(\bar m) - w_1(\bar a) - w_2(\bar m) + w_2(\bar a)$$

with

$$w_1(z) = \left(\frac12\sum_{k=1}^{\infty}\Gamma\!\left(\tfrac k2\right)\frac{(\sqrt2 z)^k}{k!}\right)^2
- \left(\frac12\sum_{k=1}^{\infty}(-1)^k\,\Gamma\!\left(\tfrac k2\right)\frac{(\sqrt2 z)^k}{k!}\right)^2,$$

$$w_2(z) = \sum_{k=1}^{\infty}\Gamma\!\left(\tfrac{2k-1}{2}\right)\Psi\!\left(\tfrac{2k-1}{2}\right)\frac{(\sqrt2 z)^{2k-1}}{(2k-1)!},$$

where $\Gamma$ is the gamma function and $\Psi(x) = \psi(x) - \psi(1)$, with $\psi$ the digamma function. One thing to be careful
about here: Bertram defines $\Psi$ as the digamma shifted by $\psi(1)$, not the plain digamma. If you use the plain digamma the
variance comes out 7-22% too high, which is how we first got it wrong. 

Graphing these results we get

![Figure 1](../results/replication/figures/B1_trade_length.png)

*Repository figure B1: first-passage mean and variance surfaces generated from the checked equations.
Figure identifiers in this repository are local identifiers; they should not be treated as a mapping to the published
article's figure numbers. Numerical table comparisons use the example parameters reported in the paper.*

To check these we simulate trades straight from the OU process and compare. The mean lines up with the formula (Table T1),
and so does the standard deviation:

The generated [Table T3](../results/replication/tables/T3_trade_length_variance.csv) reports the theoretical and simulated
standard deviations and a fourth-moment delta-method Monte Carlo standard error. Passage times are skewed; the
normal-duration shortcut sd/sqrt(2N) understates uncertainty. All 4,000 cycles per cell and the fixed seed are recorded
in the replication configuration; numerical differences are reported rather than hidden.


# Return per unit time

Once we have the trade length, the return is pretty straightforward. Every trade makes the move from entry to exit minus
the cost, $r = m - a - c$, and it takes a random amount of time $T$. Since the trades are independent, the number of trades
per unit time is governed by a renewal-reward process. Its long-run mean reward rate is $r/\mathbb{E}[T]$,
and its asymptotic variance rate is $r^2\mathbb{V}[T]/\mathbb{E}[T]^3$. These are renewal limits, not identities for
the mean or variance of the reciprocal duration. Thus,

$$\mu = \frac{m - a - c}{\mathbb{E}[T]}, \qquad \sigma^2 = \frac{(m - a - c)^2\,\mathbb{V}[T]}{\mathbb{E}[T]^3} .$$

The variance is there because the trades don't all take the same amount of time. The more irregular they are, the more
our return over any given period bounces around $\mu$.

In code all of this is only a few lines (the real versions are in `src/project/models.py`):

```python
from project.models import trade_length_mean, trade_length_var, return_mean, return_var

alpha, eta, a, m, cost = 0.03, 0.2, -0.4, 0.4, 0.05
expected_cycle = trade_length_mean(a, m, alpha, eta)
cycle_variance = trade_length_var(a, m, alpha, eta)
mean_rate = return_mean(a, m, cost, alpha, eta)
variance_rate = return_var(a, m, cost, alpha, eta)
```

To check these we simulate 10,000 trades, string them together into one long timeline, and cut it into blocks about 40
trades long. In each block the return is just $r$ times the number of trades that finished, so the mean and variance of
that, divided by the block length, should give us $\mu$ and $\sigma^2$. We also tried some uneven bands ($a \neq -m$), since
the formulas work for any $a < m$. This is with a half-life of 20 sessions, $s = 1$ and $c = 0.1$ (Table T6):

| $a$ | $m$ | $\mathbb{E}[\text{Return}]$, formula | simulated | $\mathbb{V}[\text{Return}]$, formula | simulated |
|---|---|---|---|---|---|
| -0.5 | 0.5 | 0.0119 | 0.0120 | 0.0064 | 0.0063 |
| -1 | 1 | 0.0110 | 0.0109 | 0.0078 | 0.0074 |
| -1 | 0.5 | 0.0113 | 0.0113 | 0.0075 | 0.0076 |
| -0.25 | 1 | 0.0110 | 0.0110 | 0.0073 | 0.0071 |

And over a range of bands:

![Expected return and variance of return](../results/replication/figures/F9_return_mean_variance.png)

The simulated points sit on the curves. The expected return peaks around $m \approx 0.54$: go narrower and the cost eats the
profit, go wider and we wait too long between trades. The variance keeps growing as the band widens. This shows that our simulation matches the formula.

# Optimal strategies

**Maximum expected return.** Bertram sets $\partial\mu/\partial a = \partial\mu/\partial m = 0$ and shows this forces $m = -a$, so the
best bands are symmetric around the mean. The optimal entry $a$ then solves

$$e^{\alpha a^2/\eta^2}(2a + c) - \eta\sqrt{\pi/\alpha}\,\operatorname{Erfi}\!\left(a\sqrt\alpha/\eta\right) = 0,$$

which has no closed-form solution, so we find it numerically. The left side changes sign as $a$ goes from far below zero
up to zero, so there is a root in between, and we use a standard root finder (`scipy.optimize.brentq`) that keeps halving that
interval until it lands on it. That root is the optimal entry $a$, the exit is $m = -a$, and plugging both back into
$\mu = (m - a - c)/\mathbb{E}[T]$ gives the maximum expected return $\mu^*$. He also gives a closed-form Taylor approximation of
this (his eq. 14), which we just typed in and evaluated, so we can compare it with the exact root like he does.

**Maximum Sharpe ratio.** He defines the Sharpe ratio as $S = \frac{\mu - r^*}{\sigma}$ with $r^* = \frac{r_f}{\mathbb{E}[T]}$, so the risk-free rate is
counted over the same time as one trade. This also forces $m = -a$, so again there is only one unknown, $a$. Here he doesn't give an equation to solve, he just says
to maximise $S$ with an optimization routine, so that is what we do: for a given $r_f$ we search over $a$ between a few standard
deviations out and $-c/2$ (closer than that a trade can't even cover its cost), and take the $a$ with the highest Sharpe
ratio (`scipy.optimize.minimize_scalar` on $-S$). At that $a$ we then compute $S^*$, $\mu$ and $\sigma^2$ for the table.

Bertram illustrates both with a real example from his earlier paper, a synthetic asset built from ANZ.AX and ANZ.NZ. He does not mention the time period or the method he used to estimate the parameters, but he states that they are
$\alpha = 180.9670$ and $\eta = 0.1538.$ His Tables 1 and 2 give exact numbers, so this is the cleanest test we have. Here are
his numbers next to ours:

| $c$ | $a$ (paper) | $a$ (ours) | $a^{approx}$ (paper) | $a^{approx}$ (ours) | $\mu^*$ (paper) | $\mu^*$ (ours) |
|---|---|---|---|---|---|---|
| 0.001 | -0.0047152 | -0.0047152 | -0.0048750 | -0.0048750 | 0.49236 | 0.49236 |
| 0.002 | -0.0060232 | -0.0060232 | -0.0063549 | -0.0063549 | 0.44219 | 0.44219 |
| 0.003 | -0.0069778 | -0.0069778 | -0.0074910 | -0.0074910 | 0.40214 | 0.40214 |
| 0.004 | -0.0077651 | -0.0077652 | -0.0084682 | -0.0084682 | 0.36797 | 0.36797 |
| 0.005 | -0.0084523 | -0.0084523 | -0.0093531 | -0.0093531 | 0.33790 | 0.33790 |
| 0.006 | -0.0090721 | -0.0090721 | -0.0101780 | -0.0101780 | 0.31095 | 0.31095 |
| 0.015 | -0.0133720 | -0.0133724 | -0.0165920 | -0.0165917 | 0.14860 | 0.14860 |
| 0.0175 | -0.0143940 | -0.0143939 | -0.0182670 | -0.0182666 | 0.11961 | 0.11961 |
| 0.02 | -0.0153880 | -0.0153884 | -0.0199340 | -0.0199341 | 0.09536 | 0.09536 |

*Bertram's Table 1, maximum expected return (our Table T4). Here our result is identical to Bertram's.*

| $r_f$ | $a$ (paper) | $a$ (ours) | $S^*$ (paper) | $S^*$ (ours) | $\mu$ (paper) | $\mu$ (ours) | $\sigma^2$ (paper) | $\sigma^2$ (ours) |
|---|---|---|---|---|---|---|---|---|
| 0.001 | -0.0046075 | -0.0046075 | 9.2824 | 9.2824 | 0.49231 | 0.49231 | 0.0021698 | 0.0021698 |
| 0.002 | -0.0058600 | -0.0058600 | 8.1947 | 8.1947 | 0.48757 | 0.48757 | 0.0023423 | 0.0023423 |
| 0.003 | -0.0068033 | -0.0068033 | 7.3497 | 7.3497 | 0.47782 | 0.47782 | 0.0024544 | 0.0024544 |
| 0.004 | -0.0076014 | -0.0076014 | 6.6449 | 6.6449 | 0.46638 | 0.46638 | 0.0025421 | 0.0025421 |
| 0.005 | -0.0083134 | -0.0083134 | 6.0371 | 6.0371 | 0.45405 | 0.45405 | 0.0026159 | 0.0026159 |
| 0.006 | -0.0089681 | -0.0089681 | 5.5027 | 5.5027 | 0.44115 | 0.44115 | 0.0026800 | 0.0026800 |
| 0.015 | -0.0138010 | -0.0138010 | 2.5102 | 2.5102 | 0.31271 | 0.31271 | 0.0029518 | 0.0029518 |
| 0.0175 | -0.0150020 | -0.0150021 | 2.0220 | 2.0220 | 0.27554 | 0.27554 | 0.0029215 | 0.0029214 |
| 0.02 | -0.0161780 | -0.0161784 | 1.6249 | 1.6249 | 0.23890 | 0.23890 | 0.0028357 | 0.0028357 |

*Bertram's Table 2, maximum Sharpe ratio with $c = 0.001$ (our Table T5).*

Every number matches to the precision he prints. The only differences are in the last digit of a few entries
($-0.0133724$ vs $-0.0133720$, for example), which is rounding.

# Bertram's figures

We also generated analytical figures using the same parameters. B1–B5 are repository identifiers, not published figure numbers.


![Figure 2](../results/replication/figures/B2_return.png)

*Repository figure B2, the expected return and the variance of the return. The expected return peaks near 0.5 at narrow symmetric
bands, and the variance has the two-humped shape symmetric around $m = -a$ that he points out.*

![Figure 3](../results/replication/figures/B3_sharpe.png)

*Repository figure B3, the Sharpe ratio with $r_f = 0.01$, peaking a bit under 4.*

![Figure 4](../results/replication/figures/B4_optimal_entry_vs_cost.png)

*Repository figure B4. The optimal entry moves further out as costs go up, and the Taylor approximation (dashed) drifts away from the
exact solution for larger costs.*

![Figure 5](../results/replication/figures/B5_sharpe_vs_riskfree.png)

*Repository figure B5. As the risk-free rate goes up we have to wait for bigger deviations, and the best Sharpe ratio falls off fast.*

These checks reproduce the reported numerical table entries and illustrate the analytical formulas. They do not reproduce the original ANZ price series or its estimation sample.

# Sanity check

![Bertram's strategy on simulated paths](../results/replication/figures/F5_strategy_on_a_path.png)

As a sanity check, which is not in Bertram's paper, we run his strategy on simulated OU paths. Panel (a) shows the buy and sell points on one path. Panel (b) shows the cumulative profit over 200 independent paths: the average follows Bertram's expected return μ·t, and the paths spread around it as his variance predicts.
