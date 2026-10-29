"""Real development entries (2010-2017, MLE baseline, c=$0.05): the posterior gate under the proposal's specification and the
two variants error_sim.py favours -- exact likelihood (first observation's stationary density) and a mu prior of 2 s_dev.
Exploratory: development data only, no setting is chosen here."""
import pickle
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
import ouspread.models.mcmc.metropolis as mh
from ouspread.core.bertram import m_star
from ouspread.data.pull import pair_panel, prior_constants
from error_sim import variant

tr = pd.read_csv("../../results/20261015_230722_proposal_dev/trades.csv"); tr = tr[(tr.policy == "mle") & (tr.cost == 0.05)]


def one(kind, M, at, S, q, s0, gross, v, seed):
    P = pair_panel(kind); s = P[P.M == pd.Period(M, "M")].set_index("date"); w = s[s.index <= pd.Timestamp(at)].iloc[-252:]
    mu_dev, s_dev = prior_constants(kind)
    mh.log_post = variant(v)
    e = mh.JointMH(n_draws=1000, mu_dev=mu_dev, s_dev=s_dev, cost=0.05); p = e.fit(w.level.values, np.random.default_rng(seed), w.gap.values)
    ms = m_star(p.s, 0.05); pd_ = np.mean(S <= p.mu - ms) if q > 0 else np.mean(S >= p.mu + ms)
    return dict(kind=kind, variant=v, p=pd_, U=np.std(ms) / np.mean(ms), conv=e.diagnostics()["converged"], gross=gross,
                hl_med=float(np.median(np.log(2) / p.kappa)), sd_mu=float(np.std(p.mu)) / s0)


rows = Parallel(n_jobs=-1)(delayed(one)(t.spread, t.M, t.anchor, t.S_signal, t.q, t.s0_e, t.gross, v, i)
                           for i, t in enumerate(tr.itertuples()) for v in ("joint", "exact", "joint_w2"))
d = pd.DataFrame(rows); d.to_csv("../../results/20261016_error/real_variants.csv", index=False)
pd.set_option("display.width", 200)
g = d.groupby("variant")
print(pd.concat([g.hl_med.median().rename("median half-life"), g.sd_mu.median().rename("sd(mu)/s0"), g.U.median().rename("U"),
                 g.p.median().rename("p"), g.conv.mean().rename("converged")] +
                [g.apply(lambda x, a=a, b=b: (x.conv & (x.p >= a) & (x.U <= b)).sum()).rename(f"pass p{a}/U{b}") for a, b in ((0.8, 1.0), (0.9, 0.5), (0.8, 0.5))], axis=1).round(2).to_string())
for v, x in g:
    acc = x.conv & (x.p >= 0.8)
    print(f"  {v:9s} accepted at p>=0.8: {acc.sum():3d} of {len(x)}  mean gross accepted {x[acc].gross.mean():+.2f}  rejected {x[~acc].gross.mean():+.2f}")
