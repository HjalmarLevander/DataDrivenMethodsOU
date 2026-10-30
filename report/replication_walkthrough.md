## Bertram (2010) Replication

The idea behind Bertram is that we mathmatically prove the best time to trade an Ornstein-Obeck (OU) following process. 

The inital setup of the OU is a stochastic mean-reverting process.
Here we say 

$$p_t = e^{X_t}, X_{t_0} = x_0$$

where $X_t$ satisfy the process

$$dX_t = - \alpha X_t dt + \eta dW_t$$

where $\alpha, \eta > 0$ and $W_t$ is a Wiener process.


# OU Replication

We begin the work by replicating the OU process. In Bertram's paper, all varibles are known and constant which makes the replication quite simple. All we need is a brownian motion. To simulate that we are essenitally doing

```python
import numpy as np

def brownian(T, w0=0.0, dt=1e-2, rng=None):
    rng = rng or np.random.default_rng()
    dW = rng.normal(0.0, np.sqrt(dt), int(T / dt))
    return w0 + np.concatenate([[0.0], np.cumsum(dW)])
```

With the given brownian motion we are then able to run the OU process by predefining our parameters $\alpha, \eta$.

```python
def ou_from_brownian(W, alpha, eta, x0=0.0, dt=1e-2):
    x = np.empty(len(W))
    x[0] = x0
    for t in range(1, len(W)):
        x[t] = x[t - 1] - alpha * x[t - 1] * dt + eta * (W[t] - W[t - 1])
    return x
```

(Both functions are in `src/project/models.py`; the figure below is made with them in `scripts/03_replicate.py`.)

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

Where Erfi is the imaginary error function $\frac{2}{\sqrt{\pi}} \int_0^xe^{t^2}dt$. This can be imported from th special library in scipy.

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

*His Figure 1, the expected value and variance of the trade length. The shape matches, but his E[T] axis goes up to about 1,
while his own eq. (9) gives 0.30 at the widest band, which is what we plot. Since his formulas reproduce his tables exactly,
we think the scale on that plot is off rather than the formula.*

<!-- To check these we simulate trades straight from the OU process and compare. The mean lines up with the formula (Table T1),
and so does the standard deviation:

| half-life | $\bar m$ | Bertram's formula | simulated |
|---|---|---|---|
| 20 | 0.25 | 38.8 | 39.3 ± 0.4 |
| 20 | 0.5 | 58.3 | 58.7 ± 0.7 |
| 20 | 1 | 105.4 | 104.8 ± 1.2 |
| 20 | 1.5 | 196.9 | 196.8 ± 2.2 |
| 60 | 0.25 | 116.0 | 114.8 ± 1.3 |
| 60 | 0.5 | 174.3 | 166.9 ± 1.9 |
| 60 | 1 | 315.4 | 318.9 ± 3.6 |
| 60 | 1.5 | 588.9 | 584.3 ± 6.5 | 

*Standard deviation of the trade length in sessions (Table T3), 4000 simulated trades per row.* -->

# Return per unit time

Once we have the trade length, the return is pretty straightforward. Every trade makes the move from entry to exit minus
the cost, $r = m - a - c$, and it takes a random amount of time $T$. Since the trades are independent, the number of trades
per unit time is a renewal process, and Bertram uses the renewal results $\mathbb{E}[1/T] \approx 1/\mathbb{E}[T]$ and
$\mathbb{V}[1/T] \approx \mathbb{V}[T]/\mathbb{E}[T]^3$ to get the expected return and the variance of the return per unit time,

$$\mu = \frac{m - a - c}{\mathbb{E}[T]}, \qquad \sigma^2 = \frac{(m - a - c)^2\,\mathbb{V}[T]}{\mathbb{E}[T]^3} .$$

The variance is there because the trades don't all take the same amount of time. The more irregular they are, the more
our return over any given period bounces around $\mu$.

In code all of this is only a few lines (the real versions are in `src/project/models.py`):

```python
def bar(level, alpha, eta):                      # Bertram's rescaled level
    return level * sqrt(2 * alpha) / eta

def E_T(a, m, alpha, eta):                       # expected trade length
    return pi * (erfi(bar(m) / sqrt(2)) - erfi(bar(a) / sqrt(2))) / alpha

def V_T(a, m, alpha, eta):                       # variance of trade length
    def w1(z):
        up   = sum(gamma(k / 2) * (sqrt(2) * z) ** k / factorial(k) for k in 1..K)
        down = sum((-1) ** k * gamma(k / 2) * (sqrt(2) * z) ** k / factorial(k) for k in 1..K)
        return (up / 2) ** 2 - (down / 2) ** 2
    def w2(z):
        return sum(gamma(j / 2) * (digamma(j / 2) - digamma(1)) * (sqrt(2) * z) ** j / factorial(j)
                   for j in 1, 3, 5, ..., 2K - 1)
    return (w1(bar(m)) - w1(bar(a)) - w2(bar(m)) + w2(bar(a))) / alpha ** 2

def E_return(a, m, c, alpha, eta):               # expected return per unit time
    return (m - a - c) / E_T(a, m, alpha, eta)

def V_return(a, m, c, alpha, eta):               # variance of return per unit time
    return (m - a - c) ** 2 * V_T(a, m, alpha, eta) / E_T(a, m, alpha, eta) ** 3
```

To check these we simulate 20,000 trades, string them together into one long timeline, and cut it into blocks about 40
trades long. In each block the return is just $r$ times the number of trades that finished, so the mean and variance of
that, divided by the block length, should give us $\mu$ and $\sigma^2$. We also tried some uneven bands ($a \neq -m$), since
the formulas work for any $a < m$. This is with a half-life of 20 sessions, $s = 1$ and $c = 0.1$ (Table T6):

| $a$ | $m$ | $\mathbb{E}[\text{Return}]$, formula | simulated | $\mathbb{V}[\text{Return}]$, formula | simulated |
|---|---|---|---|---|---|
| -0.5 | 0.5 | 0.0119 | 0.0117 | 0.0064 | 0.0060 |
| -1 | 1 | 0.0110 | 0.0110 | 0.0078 | 0.0074 |
| -1 | 0.5 | 0.0113 | 0.0113 | 0.0075 | 0.0079 |
| -0.25 | 1 | 0.0110 | 0.0109 | 0.0073 | 0.0069 |

And over a range of bands:

![Expected return and variance of return](../results/replication/figures/F9_return_mean_variance.png)

The simulated points sit on the curves. The expected return peaks around $m \approx 0.54$: go narrower and the cost eats the
profit, go wider and we wait too long between trades. The variance keeps growing as the band widens. This highlights that our code is similar to the given formula. 

# Optimal strategies

**Maximum expected return.** Bertram sets $\partial\mu/\partial a = \partial\mu/\partial m = 0$ and shows this forces $m = -a$, so the
best bands are symmetric around the mean. The optimal entry $a$ then solves

$$e^{\alpha a^2/\eta^2}(2a + c) - \eta\sqrt{\pi/\alpha}\,\operatorname{Erfi}\!\left(a\sqrt\alpha/\eta\right) = 0,$$

which has no closed-form solution, so we find it numerically. The left side changes sign as $a$ goes from far below zero
up to zero, so there is a root in between, and we use a standard root finder (`scipy.optimize.brentq`) that keeps halving that
interval until it lands on it. That root is the optimal entry $a$, the exit is $m = -a$, and plugging both back into
$\mu = (m - a - c)/\mathbb{E}[T]$ gives the maximum expected return $\mu^*$. He also gives a closed-form Taylor approximation of
this (his eq. 14), which we just typed in and evaluated, so we can compare it with the exact root like he does.

**Maximum Sharpe ratio.** He defines the Sharpe ratio as $S = (\frac{\mu - r^*}{\sigma}$ with $r^* = \frac{r_f}{\mathbb{E}[T]}$, so the risk-free rate is
counted over the same time as one trade. This also forces $m = -a$, so again there is only one unknown, $a$. Here he doesn't give an equation to solve, he just says
to maximise $S$ with an optimization routine, so that is what we do: for a given $r_f$ we search over $a$ between a few standard
deviations out and $-c/2$ (closer than that a trade can't even cover its cost), and take the $a$ with the highest Sharpe
ratio (`scipy.optimize.minimize_scalar` on $-S$). At that $a$ we then compute $S^*$, $\mu$ and $\sigma^2$ for the table.

Bertram illustrates both with a real example from his earlier paper, a synthetic asset built from ANZ.AX and ANZ.NZ. He does not mention the timeperiod, or method for approximating varibles, however he stated that they had
$\alpha = 180.9670$ and $\eta = 0.1538.$ His Tables 1 and 2 give exact numbers, so this is the cleanest test we have. Here are
his numbers next to ours:

| $c$ | $a$ (paper) | $a$ (ours) | $a^{approx}$ (paper) | $a^{approx}$ (ours) | $\mu^*$ (paper) | $\mu^*$ (ours) |
|---|---|---|---|---|---|---|
| 0.001 | -0.0047200 | -0.0047200 | -0.0048800 | -0.0048800 | 0.49236 | 0.49236 |
| 0.002 | -0.0060200 | -0.0060200 | -0.0063500 | -0.0063500 | 0.44219 | 0.44219 |
| 0.003 | -0.0069800 | -0.0069800 | -0.0074900 | -0.0074900 | 0.40214 | 0.40214 |
| 0.004 | -0.0077700 | -0.0077700 | -0.0084700 | -0.0084700 | 0.36797 | 0.36797 |
| 0.005 | -0.0084500 | -0.0084500 | -0.0093500 | -0.0093500 | 0.33790 | 0.33790 |
| 0.006 | -0.0090700 | -0.0090700 | -0.0101800 | -0.0101800 | 0.31095 | 0.31095 |
| 0.015 | -0.0133700 | -0.0133700 | -0.0165900 | -0.0165900 | 0.14860 | 0.14860 |
| 0.0175 | -0.0143900 | -0.0143900 | -0.0182700 | -0.0182700 | 0.11961 | 0.11961 |
| 0.02 | -0.0153900 | -0.0153900 | -0.0199300 | -0.0199300 | 0.09536 | 0.09536 |

*Bertram's Table 1, maximum expected return (our Table T4). Here our result is idenitcal to Bertram's.*

| $r_f$ | $a$ (paper) | $a$ (ours) | $S^*$ (paper) | $S^*$ (ours) | $\mu$ (paper) | $\mu$ (ours) | $\sigma^2$ (paper) | $\sigma^2$ (ours) |
|---|---|---|---|---|---|---|---|---|
| 0.001 | -0.0046100 | -0.0046100 | 9.2824 | 9.2824 | 0.49231 | 0.49231 | 0.0021700 | 0.0021700 |
| 0.002 | -0.0058600 | -0.0058600 | 8.1947 | 8.1947 | 0.48757 | 0.48757 | 0.0023400 | 0.0023400 |
| 0.003 | -0.0068000 | -0.0068000 | 7.3497 | 7.3497 | 0.47782 | 0.47782 | 0.0024500 | 0.0024500 |
| 0.004 | -0.0076000 | -0.0076000 | 6.6449 | 6.6449 | 0.46638 | 0.46638 | 0.0025400 | 0.0025400 |
| 0.005 | -0.0083100 | -0.0083100 | 6.0371 | 6.0371 | 0.45405 | 0.45405 | 0.0026200 | 0.0026200 |
| 0.006 | -0.0089700 | -0.0089700 | 5.5027 | 5.5027 | 0.44115 | 0.44115 | 0.0026800 | 0.0026800 |
| 0.015 | -0.0138000 | -0.0138000 | 2.5102 | 2.5102 | 0.31271 | 0.31271 | 0.0029500 | 0.0029500 |
| 0.0175 | -0.0150000 | -0.0150000 | 2.0220 | 2.0220 | 0.27554 | 0.27554 | 0.0029200 | 0.0029200 |
| 0.02 | -0.0161800 | -0.0161800 | 1.6249 | 1.6249 | 0.23890 | 0.23890 | 0.0028400 | 0.0028400 |

*Bertram's Table 2, maximum Sharpe ratio with $c = 0.001$ (our Table T5).*

Every number matches to the precision he prints. The only differences are in the last digit of two entries
($-0.0133724$ vs $-0.0133720$, for example), which is rounding.

# Bertram's figures

We also redrew his figures with the same parameters.


![Figure 2](../results/replication/figures/B2_return.png)

*His Figure 2, the expected return and the variance of the return. The expected return peaks near 0.5 at narrow symmetric
bands, and the variance has the two-humped shape symmetric around $m = -a$ that he points out.*

![Figure 3](../results/replication/figures/B3_sharpe.png)

*His Figure 3, the Sharpe ratio with $r_f = 0.01$, peaking a bit under 4.*

![Figure 4](../results/replication/figures/B4_optimal_entry_vs_cost.png)

*His Figure 4. The optimal entry moves further out as costs go up, and the Taylor approximation (dashed) drifts away from the
exact solution for larger costs.*

![Figure 5](../results/replication/figures/B5_sharpe_vs_riskfree.png)

*His Figure 5. As the risk-free rate goes up we have to wait for bigger deviations, and the best Sharpe ratio falls off fast.*

Comparing our result and figures to Bertram's it is clear that we have replicated the numbers and results he was able to create. 