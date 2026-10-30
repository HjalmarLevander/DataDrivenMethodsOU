## Bertram (2010) Replication

The idea behind Bertram is that we mathmatically prove the best time to trade an Ornstein-Obeck (OU) following process. 

The inital setup of the OU is a stochastic mean-reverting process.
Here we say 

$$p_t = e^{X_t}, X_{t_0} = x_0$$

where $X_t$ satisfy the process

$$dX_t = - \alpha X_t dt + \nu dW_t$$

where $\alpha, \nu > 0$ and $W_t$ is a Wiener process.


# OU Replication

We begin the work by replicating the OU process. In Bertram's paper, all varibles are known and constant which makes the replication quite simple. All we need is essentially a brownian motion. To simulate that we are essenitally doing

```python
import numpy as np

def brownian(T, w0=0.0, dt=1e-2, rng=None):
    """Brownian motion on [0, T]: independent Gaussian increments dW ~ N(0, dt), accumulated."""
    rng = rng or np.random.default_rng()
    dW = rng.normal(0.0, np.sqrt(dt), int(T / dt))
    return w0 + np.concatenate([[0.0], np.cumsum(dW)])
```

With the given brownian motion we are then able to run the OU process by predefining our parameters $\alpha, \nu$.

```python
def ou_from_brownian(W, alpha, nu, x0=0.0, dt=1e-2):
    """Euler steps of dX = -alpha X dt + nu dW, driven by a given Brownian path W."""
    x = np.empty(len(W))
    x[0] = x0
    for t in range(1, len(W)):
        x[t] = x[t - 1] - alpha * x[t - 1] * dt + nu * (W[t] - W[t - 1])
    return x
```

(Both functions are in `src/project/models.py`; the figure below is made with them in `scripts/03_replicate.py`.)

Running this for multiple $\alpha, \nu$ gives us the simulations below.

![OU paths for a grid of alpha and nu](../results/replication/figures/F7_ou_alpha_nu_grid.png)

*Figure F7. One Brownian path $W$ drives every curve, so only the parameters differ. Left to right, $\nu$ grows: the swings
widen. Within a panel, $\alpha$ grows from blue to green: the pull back to zero is stronger, so deviations die out faster
(half-lives 69, 20 and 5 sessions).*

