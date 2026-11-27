"""Sequential Metropolis-Hastings for the proposal's OU posterior.

Target = the submitted proposal's (Section 3, step 1), evaluated by ouspread.models.mcmc.metropolis.log_post:
    z = (log h, log s, mu), h = half-life in sessions:  log h ~ U(log 1, log 2000),  log(s / s_dev) ~ N(0, 1.5^2),
    mu ~ N(mu_dev, (5 s_dev)^2),  times the conditional OU (AR(1)) likelihood of the six sums S the engine keeps
    (the contract year so far, plus earlier contract years scaled to 250 sessions).
    (mu_dev, s_dev) = mean and sd of the earlier years' levels (the anchor); without one, of the year so far.
Checked against the full-chain JointMH on 144 decision days: 0 decisions differ.
Sampler: N_CHAINS random-walk Metropolis chains in u = (log h, log sigma_d, mu) -- JointMH's unit-Jacobian shear -- with
proposal covariance 2.38^2/3 x the chains' current covariance (re-estimated every 25 steps), one proposal in five 3x wider.
The chains live through the contract year: the first draws() starts them around the MLE as JointMH does and burns in
BURN steps; every later draws() first runs STEPS_PER_OBS steps per observation added since the last call
(MIN_STEPS..MAX_STEPS).
draws() returns the chain states, so every vote uses N_CHAINS posterior draws, as before.
"""
import numpy as np

from ouspread.models.mcmc.metropolis import LOG2, LOGH, joint_mle, log_post

N_CHAINS, BURN, STEPS_PER_OBS, MIN_STEPS, MAX_STEPS = 500, 500, 20, 40, 600   # mcmc_check: 0 of 144 decisions differ


def to_z(u):
    return np.stack([u[:, 0], u[:, 1] - 0.5 * np.log(-np.expm1(-2 * LOG2 / np.exp(u[:, 0]))), u[:, 2]], -1)


class SeqMH:
    def __init__(self, anchor=None):
        self.S, self.anchor, self.u, self.n_seen, self.accept = np.zeros((1, 6)), anchor, None, 0.0, []

    def stats(self):
        return {"by_gap": {1: tuple(self.S[0])}, "shift": 0.0, "w0": 1.0}

    def dev(self):
        if self.anchor is not None:
            return self.anchor
        n, _, Sb, _, Sbb, _ = self.S[0]
        m = Sb / n
        return m, np.sqrt(max(Sbb / n - m * m, 1e-12))

    def move(self, steps, rng):
        st, (mu_dev, s_dev) = self.stats(), self.dev()
        post = lambda u: log_post(to_z(u), st, mu_dev, s_dev)
        if self.u is None:                                          # JointMH's dispersed starts around the MLE
            z = joint_mle(st)
            scale = float(np.exp(z[1]))
            u0 = np.array([z[0], z[1] + 0.5 * np.log(-np.expm1(-2 * LOG2 / np.exp(z[0]))), z[2]])
            self.u = u0 + rng.uniform(-1, 1, (N_CHAINS, 3)) * np.array([1.0, 0.1, 1.5 * scale])
            self.u[:, 0] = np.clip(self.u[:, 0], *LOGH)
        lp, acc = post(self.u), 0.0
        for k in range(steps):
            if k % 25 == 0:
                L = np.linalg.cholesky(2.38 ** 2 / 3 * np.cov(self.u.T) + 1e-12 * np.eye(3))
            prop = self.u + np.where(rng.random(N_CHAINS) < 0.2, 3.0, 1.0)[:, None] * rng.standard_normal((N_CHAINS, 3)) @ L.T
            lq = post(prop)
            ok = np.log(rng.random(N_CHAINS)) < lq - lp
            self.u[ok], lp[ok], acc = prop[ok], lq[ok], acc + ok.mean()
        self.accept.append(acc / max(steps, 1))

    def draws(self, n, rng):
        new = self.S[0, 0] - self.n_seen
        self.move(BURN if self.u is None else int(np.clip(STEPS_PER_OBS * new, MIN_STEPS, MAX_STEPS)), rng)
        self.n_seen = self.S[0, 0]
        z = to_z(self.u)
        return (LOG2 / np.exp(z[:, 0]))[None], np.exp(z[:, 1])[None], z[:, 2][None]
