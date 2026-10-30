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

Bertram works in rescaled, unit-free variables. Levels are measured in units of the process's long-run standard
deviation $\eta / \sqrt{2\alpha}$, and time in units of the reversion time $1/\alpha$:

$$\bar{a} = a\,\frac{\sqrt{2\alpha}}{\eta}, \qquad \bar{m} = m\,\frac{\sqrt{2\alpha}}{\eta}, \qquad \bar{t} = \alpha t .$$

The strategy enters at $\bar a$ and exits at $\bar m$ (with $\bar a < \bar m$), then waits to return to $\bar a$. One trade lasts
$T = T_1 + T_2$, the passage time from $\bar a$ to $\bar m$ plus the passage time back. Its mean is

$$\mathbb{E}[T] = \pi\left(\operatorname{Erfi}\!\left(\bar m/\sqrt{2}\right) - \operatorname{Erfi}\!\left(\bar a/\sqrt{2}\right)\right),
\qquad \operatorname{Erfi}(x) = -i\,\operatorname{Erf}(ix),$$

and its variance is

$$\mathbb{V}[T] = w_1(\bar m) - w_1(\bar a) - w_2(\bar m) + w_2(\bar a),$$

where

$$w_1(z) = \left(\frac12\sum_{k=1}^{\infty}\Gamma\!\left(\tfrac k2\right)\frac{(\sqrt2 z)^k}{k!}\right)^2
- \left(\frac12\sum_{k=1}^{\infty}(-1)^k\,\Gamma\!\left(\tfrac k2\right)\frac{(\sqrt2 z)^k}{k!}\right)^2,$$

$$w_2(z) = \sum_{k=1}^{\infty}\Gamma\!\left(\tfrac{2k-1}{2}\right)\Psi\!\left(\tfrac{2k-1}{2}\right)\frac{(\sqrt2 z)^{2k-1}}{(2k-1)!},$$

with $\Gamma$ the gamma function and $\Psi$ the digamma function. Both results are in the rescaled time $\bar t$; dividing
$\mathbb{E}[T]$ by $\alpha$ and $\mathbb{V}[T]$ by $\alpha^2$ gives sessions.

**Check against simulation.** We simulate trades directly from the OU process and compare them with the formulas.
The mean matches Bertram's $\mathbb{E}[T]$ (Table T1). For the variance, the table below evaluates his formula exactly as
printed; Bertram gives no numerical values of his own, so the comparison is with our simulated trades.

Standard deviation of the trade length, in sessions (Table T3; 4000 simulated trades per row):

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

As printed, the formula overstates the standard deviation by 7-22%. Replacing $\Psi$ by $\Psi - \Psi(1)$ (adding Euler's
constant $\gamma \approx 0.577$ to the digamma) brings it within about 2% of the simulation in every row but one (4%), so we
use that form in the rest of the replication. The printed equation also has two evident typos, $w_2(m)$ for $w_2(\bar m)$
and $\sqrt2\,x$ for $\sqrt2\,z$.

**Bertram's Figure 1.** With his parameters ($\alpha = 180.967$, $\eta = 0.1538$, $c = 0.001$) we evaluate $\mathbb{E}[T]$ and
$\mathbb{V}[T]$ on his grid of entry levels $a$ and exit levels $m$ in $[-0.02, 0.02]$.

![Bertram's Figure 1 reproduced](../results/replication/figures/F8_bertram_fig1.png)

*Figure F8. Same layout as Bertram's Figure 1, and the same shape. The trade is longest and most variable for the widest
band ($a = -0.02$, $m = 0.02$); both surfaces fall steeply as either level moves toward zero; both are zero where $a \ge m$
(no trade). The heights differ: our maximum is $\mathbb{E}[T] = 0.30$ and $\mathbb{V}[T] = 0.039$, while his axes show
about 1 and 0.45. The ratio $\mathbb{V}/\mathbb{E}^2$ agrees (0.43 here, about 0.45 in his figure), and scaling the levels by a factor of
1.22 reproduces both of his corner values ($\mathbb{E} = 1.0$, $\mathbb{V} = 0.47$). So the formulas agree with his figure,
but the paper does not state the conversion from $a, m$ to $\bar a, \bar m$ used for it. We use
$\bar m = m\sqrt{2\alpha}/\eta$, under which his $\mathbb{E}[T]$ matches our simulations exactly.*
