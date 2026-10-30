## Bertram (2010) Replication

The idea behind Bertram is that we mathmatically prove the best time to trade an Ornstein-Obeck (OU) following process. 

The inital setup of the OU is a stochastic mean-reverting process.
Here we say 

$$p_t = e^{X_t}, X_{t_0} = x_0$$

where $X_t$ satisfy the process

$$dX_t = - \alpha X_t dt + \eta dW_t$$

where $\alpha, \eta > 0$ and $W_t$ is a Wiener process.


# OU Replication

We begin the work by replicating the OU process. In Bertram's paper, all varibles are known and constant which makes the replication quite simple. All we need is essentially a brownian motion. To simulate that we are essenitally doing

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

# Building the predictive math

Given the OU engine, we want to rpelicate the behavior of Bertam's paper. Recall Bertam defines $T_1, T_2$ which is the time for the proces to travel from $a$ to $m$ and $m$ to $a$ respectivley. 

The derrivations eventually show that 
$$E[T] = \pi (Erfi(\bar{m} / \sqrt(2)) - Erfi(\bar(a) / \sqrt(2))$$ where the bar noti


# Trade length: mean and variance

Bertram does all of his math in rescaled units, which is where the bars come from. Instead of measuring the levels in
log price, he measures them in units of how far the process typically wanders, $\eta / \sqrt{2\alpha}$, and he measures time in
units of $1/\alpha$. So

$$\bar{a} = a\,\frac{\sqrt{2\alpha}}{\eta}, \qquad \bar{m} = m\,\frac{\sqrt{2\alpha}}{\eta}, \qquad \bar{t} = \alpha t .$$

The nice thing about this is that the rescaled process looks the same for every $\alpha$ and $\eta$, so he only has to solve
the problem once. To get back to real units we just multiply the levels back out and divide the times by $\alpha$.

The trade is: we buy at $\bar a$, sell at $\bar m$, and then wait for the process to come back down to $\bar a$. So one full
trade is $T = T_1 + T_2$, the time to go up plus the time to come back. Bertram shows the expected trade length is

$$\mathbb{E}[T] = \pi\left(\operatorname{Erfi}\!\left(\bar m/\sqrt{2}\right) - \operatorname{Erfi}\!\left(\bar a/\sqrt{2}\right)\right)$$

where $\operatorname{Erfi}(x) = -i\,\operatorname{Erf}(ix)$ is the imaginary error function, and the variance of the trade length is

$$\mathbb{V}[T] = w_1(\bar m) - w_1(\bar a) - w_2(\bar m) + w_2(\bar a)$$

with

$$w_1(z) = \left(\frac12\sum_{k=1}^{\infty}\Gamma\!\left(\tfrac k2\right)\frac{(\sqrt2 z)^k}{k!}\right)^2
- \left(\frac12\sum_{k=1}^{\infty}(-1)^k\,\Gamma\!\left(\tfrac k2\right)\frac{(\sqrt2 z)^k}{k!}\right)^2,$$

$$w_2(z) = \sum_{k=1}^{\infty}\Gamma\!\left(\tfrac{2k-1}{2}\right)\Psi\!\left(\tfrac{2k-1}{2}\right)\frac{(\sqrt2 z)^{2k-1}}{(2k-1)!},$$

where $\Gamma$ is the gamma function and $\Psi$ the digamma function. Both are in the rescaled time, so we divide
$\mathbb{E}[T]$ by $\alpha$ and $\mathbb{V}[T]$ by $\alpha^2$ to get sessions.

To check these we simulate trades straight from the OU process and compare. The mean lines up with Bertram's formula
(Table T1). The variance was more interesting. Bertram doesn't give any numbers of his own, so all we can do is compare
his formula with our simulated trades:

| half-life | $\bar m$ | Bertram's formula | simulated |
|---|---|---|---|
| 20 | 0.25 | 45.9 | 39.3 ± 0.4 |
| 20 | 0.5 | 68.2 | 58.7 ± 0.7 |
| 20 | 1 | 118.3 | 104.8 ± 1.2 |
| 20 | 1.5 | 210.5 | 196.8 ± 2.2 |
| 60 | 0.25 | 137.4 | 114.8 ± 1.3 |
| 60 | 0.5 | 203.9 | 166.9 ± 1.9 |
| 60 | 1 | 353.8 | 318.9 ± 3.6 |
| 60 | 1.5 | 629.8 | 584.3 ± 6.5 |

*Standard deviation of the trade length in sessions (Table T3), 4000 simulated trades per row.*

As printed, the formula comes out 7-22% too high. When we swap $\Psi$ for $\Psi - \Psi(1)$, which is the same as adding
Euler's constant $\gamma \approx 0.577$ to the digamma, it lands within about 2% of the simulation in every row but one (4%).
So we use that version from here on. The printed equation also has two small typos: it says $w_2(m)$ where it should be
$w_2(\bar m)$, and $\sqrt2\,x$ where it should be $\sqrt2\,z$.

## Bertram's Figure 1

Bertram's Figure 1 plots $\mathbb{E}[T]$ and $\mathbb{V}[T]$ over a grid of entry levels $a$ and exit levels $m$, using
$\alpha = 180.967$, $\eta = 0.1538$ and $c = 0.001$. We ran the same thing.

![Bertram's Figure 1 reproduced](../results/replication/figures/F8_bertram_fig1.png)

The shape matches his. The trade is longest, and the most variable, when the band is widest ($a = -0.02$, $m = 0.02$),
both surfaces drop off fast as either level moves toward zero, and both are zero when $a \ge m$ since there is no trade.

The heights don't match exactly. Our peak is $\mathbb{E}[T] = 0.30$ and $\mathbb{V}[T] = 0.039$, while his axes go up to
about 1 and 0.45. But the ratio $\mathbb{V}/\mathbb{E}^2$ is the same (0.43 for us, about 0.45 for him), and if we scale
the levels up by 1.22 we get both of his corner values ($\mathbb{E} = 1.0$, $\mathbb{V} = 0.47$). So the formulas agree with
his figure. The paper just doesn't say how he converted $a, m$ into $\bar a, \bar m$ for this plot. We stick with
$\bar m = m\sqrt{2\alpha}/\eta$, since that is the one where his $\mathbb{E}[T]$ matches our simulations exactly.

# Return per unit time

Once we have the trade length, the return is pretty straightforward. Every trade makes the move from entry to exit minus
the cost, $r = m - a - c$, and it takes a random amount of time $T$. Over a long stretch we fit in about $t / \mathbb{E}[T]$
trades, so the expected return and the variance of the return per unit time are

$$\mu = \mathbb{E}[\text{Return}] = \frac{m - a - c}{\mathbb{E}[T]}, \qquad
\sigma^2 = \mathbb{V}[\text{Return}] = \frac{(m - a - c)^2\,\mathbb{V}[T]}{\mathbb{E}[T]^3} .$$

The variance is there because the trades don't all take the same amount of time. The more irregular they are, the more
our return over any given period bounces around $\mu$.

In code all four of these are only a few lines each (the real versions are in `src/project/models.py`):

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
Bertram's formulas work for any $a < m$. This is with a half-life of 20 sessions, $s = 1$ and $c = 0.1$ (Table T5):

| $a$ | $m$ | $\mathbb{E}[\text{Return}]$, formula | simulated | $\mathbb{V}[\text{Return}]$, formula | simulated |
|---|---|---|---|---|---|
| -0.5 | 0.5 | 0.0119 | 0.0117 | 0.0064 | 0.0060 |
| -1 | 1 | 0.0110 | 0.0110 | 0.0078 | 0.0074 |
| -1 | 0.5 | 0.0113 | 0.0113 | 0.0075 | 0.0079 |
| -0.25 | 1 | 0.0110 | 0.0109 | 0.0073 | 0.0069 |

And the same thing over a range of bands, so we can see the whole curve:

![Expected return and variance of return](../results/replication/figures/F9_return_mean_variance.png)

The simulated points sit on Bertram's curves. The expected return has a clear peak around $m \approx 0.54$, which is the
optimal band from before: go narrower and the cost eats the profit, go wider and we wait too long between trades. The
variance keeps growing as the band gets wider. The means agree to within about 2% and the variances to within their
sampling error (about 6% with 500 blocks). We had to check the barrier finely here, every 0.001 sessions. With a coarser
step the simulated trades come out a bit too long, the same effect as in Table T1b.
