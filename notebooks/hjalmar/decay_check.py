"""Do the decay-weighted estimates behave as they should?  Effective sample size, centre, half-life, scale, threshold and
posterior uncertainty for decay half-lives none / 252 / 126 / 63 on three 252-day windows: a stable OU (true centre 20),
an OU whose centre jumps 20 -> 25 at day 126 (decay should follow it), and a real distillate window (2015-06)."""
import numpy as np, pandas as pd
from ouspread.backtest.proposal import Config, Fits
from ouspread.core.bertram import m_star
from ouspread.core.ou import decay_weights, kappa_from_half_life, simulate_ou
from ouspread.models.mcmc.metropolis import JointMH, JointMLE

rng = np.random.default_rng(3); x = simulate_ou(252, kappa_from_half_life(20), 3.0, rng)
f = Fits("D", Config()); M = f.candidate["2015-06-01":].iloc[0]
windows = {"stable OU (centre 20)": 20 + x, "centre jump 20->25": 20 + x + 5.0 * (np.arange(252) >= 126),
           f"real distillate {M} @2015-06": f.window(M, f.anchor[f.candidate["2015-06-01":].index[0]])[0]}
rows = []
for name, y in windows.items():
    for d in (None, 252, 126, 63):
        w = np.ones(252) if d is None else decay_weights(252, d)
        m = JointMLE(likelihood="exact", decay=d).fit(y, None); p = JointMH(n_draws=4000, likelihood="exact", decay=d, cost=0.05, mu_dev=y.mean(), s_dev=y.std()).fit(y, np.random.default_rng(1))
        ms = m_star(p.s, 0.05)
        rows.append({"window": name, "decay": "none" if d is None else d, "n_eff": round(w.sum() ** 2 / (w ** 2).sum()),
                     "mle mu": m.mu[0], "mle half-life": np.log(2) / m.kappa[0], "mle s": m.s[0], "m0": float(m_star(m.s[0], 0.05)),
                     "post mu": np.median(p.mu), "post sd(mu)": p.mu.std(), "post half-life": np.median(np.log(2) / p.kappa), "U": ms.std() / ms.mean(), "last price": y[-1]})
pd.set_option("display.width", 220); print(pd.DataFrame(rows).set_index(["window", "decay"]).round(2).to_string())
