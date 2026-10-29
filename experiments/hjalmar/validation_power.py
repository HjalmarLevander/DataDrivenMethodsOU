"""How much can the frozen validation run tell us? (pre-registered, DECISIONS 2026-10-24; development trades only, 2018-20 untouched)

Frozen criterion: distillate band (p0 0.8, U <= 0.4) net > 0 over 2018-20 with mean net per trade > 0; inconclusive below 6 trades.
Trade count ~ Poisson(development rate x years); trades resampled from the development ledger re-centred to a hypothesised true mean.
The ratio P(outcome | edge) / P(outcome | no edge) is how much the outcome should move anyone's belief.
Usage: python validation_power.py
"""
import numpy as np

from ouspread.backtest.proposal import Config, Fits, filter_policy, run
from ouspread.data.pull import REPO_ROOT

cfg, rng, L = Config(), np.random.default_rng(3), []
say = lambda s: (print(s), L.append(s))
f = Fits("D", cfg)
for per, yrs in ((("2010-01-01", "2017-12-31"), 8.0), (("2006-10-01", "2017-12-31"), 11.25)):
    _, tr = run(f, filter_policy(0.8, 0.4), cfg, *per); x = tr.net.values; n, m, s = len(x), x.mean(), x.std(ddof=1)
    say(f"\nDevelopment ledger {per[0][:7]}..{per[1][:7]}: {n} distillate band trades, mean {m:+.2f} $/bbl, sd {s:.2f}, rate {n / yrs:.2f}/yr")
    for label, years in (("2018-20 (frozen spec)", 3), ("2018-25 pooled (departs from the split; Hjalmar decides)", 8)):
        lam = n / yrs * years; P = {}
        for mu in (m, m / 2, 0.0):
            k = rng.poisson(lam, 20000); res = np.empty(len(k), "U4"); tstat = np.zeros(len(k))
            for i, kk in enumerate(k):
                if kk < 6:
                    res[i] = "inc"; continue
                d = rng.choice(x - m + mu, kk); res[i] = "succ" if d.sum() > 0 else "fail"; tstat[i] = d.mean() / (d.std(ddof=1) / np.sqrt(kk))
            P[mu] = {o: np.mean(res == o) for o in ("succ", "fail", "inc")} | {"t>1.645": np.mean(tstat > 1.645)}
        say(f"  {label}: expected {lam:.1f} trades")
        for mu, p in P.items():
            say(f"    true mean {mu:+.2f}: P(success) {p['succ']:.2f}  P(failure) {p['fail']:.2f}  P(inconclusive) {p['inc']:.2f}  | P(t > 1.645) {p['t>1.645']:.2f}")
        for mu in (m, m / 2):
            say(f"    likelihood ratio, edge {mu:+.2f} vs none: a success x{P[mu]['succ'] / P[0.0]['succ']:.2f}, a failure x{P[mu]['fail'] / P[0.0]['fail']:.2f}, "
                f"t > 1.645 x{P[mu]['t>1.645'] / max(P[0.0]['t>1.645'], 1e-9):.1f}")
(REPO_ROOT / "results" / "20261024_truth_sim" / "validation_power.txt").write_text("\n".join(L) + "\n")
