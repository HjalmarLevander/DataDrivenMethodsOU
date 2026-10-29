"""What did the gate band (p0 = 0.8, U <= 0.4) see in 2011-12, the years it lost on gasoline and won on distillate?  Development data.

Per trade: what the posterior said at entry (boundary agreement p, threshold noise U, posterior median half-life, centre uncertainty
sd(mu)/s0, entry depth in s0) and what happened (exit reason, days held, net $/bbl, how far the spread moved against the centre).
"""
import numpy as np
import pandas as pd

from ouspread.backtest.proposal import Config, Fits, filter_policy, run

cfg = Config()
pd.set_option("display.width", 250)
for kind, name in (("G", "gasoline"), ("D", "distillate")):
    f = Fits(kind, cfg); f.precompute("2010-01-01", "2017-12-31")
    _, tr = run(f, filter_policy(0.8, 0.4), cfg, record_gate=True)
    tr = tr[(tr.signal >= "2011-01-01") & (tr.signal <= "2012-12-31")].copy()
    post = [f.mcmc(M, a) for M, a in zip(tr.M, tr.anchor)]
    tr["hl_post"] = [np.median(np.log(2) / p["kappa"]) for p in post]
    tr["sd_mu/s0"] = [np.std(p["mu"]) for p in post] / tr.s0_e
    tr["depth_s0"] = (tr.S_signal - tr.mu_e).abs() / tr.s0_e
    tr["side_"] = np.where(tr.q > 0, "long", "short")
    tr["moved_away_s0"] = -tr.q * (tr.exit - tr.entry) / tr.s0_e        # > 0 = spread kept moving away from the centre
    cols = ["M", "side_", "signal", "exit_signal", "held", "exit_reason", "S_signal", "mu_e", "s0_e", "depth_s0", "p", "U", "hl_post",
            "sd_mu/s0", "moved_away_s0", "net"]
    print(f"\n=== {name}: {len(tr)} gate-band trades in 2011-12, net {tr.net.sum():+.1f} $/bbl ===")
    print(tr[cols].round(2).to_string(index=False))
    f.save()
