"""The engine's posterior (futures/mcmc.py) recovers the parameters of a simulated OU, and its MLE start matches a
brute-force maximum of the same likelihood."""
import numpy as np
import pytest

from project.futures.mcmc import LOG2, VolMH, _profile, joint_mle, pair_terms, vsums
from project.models import simulate_ou


@pytest.mark.parametrize("hl,seed", [(5, 1), (20, 2), (20, 7)])
def test_posterior_recovers_simulated_ou(hl, seed):
    """1,500 sessions of OU (half-life hl, s = 2, mu = 5), constant volatility: the 2-98% posterior interval of each
    parameter covers the truth, and the volatility exponent beta stays near 0."""
    rng = np.random.default_rng(seed)
    x = 5.0 + simulate_ou(1500, LOG2 / hl, 2.0, rng)
    k, s, mu, beta = VolMH((x.mean(), x.std()), *vsums(x), n_chains=300).draws(rng)
    for name, d, truth in (("half-life", LOG2 / k, hl), ("s", s, 2.0), ("mu", mu, 5.0)):
        lo, hi = np.quantile(d, [0.02, 0.98])
        assert lo < truth < hi, (name, lo, hi)
    assert abs(np.median(beta)) <= 0.3


def test_mle_start_is_the_likelihood_maximum():
    x = simulate_ou(600, LOG2 / 15, 1.0, np.random.default_rng(3))
    S = tuple(pair_terms(x[:-1], x[1:]).sum(0))
    z = joint_mle(S)
    g = np.linspace(0, np.log(2000), 200_001)
    assert abs(z[0] - g[np.argmax(_profile(S, g)[0])]) < 1e-3
