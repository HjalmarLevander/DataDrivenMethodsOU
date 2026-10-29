"""Read error_sim.csv and print the decomposition used in report/research_log/ERROR_ANALYSIS.md."""
import sys

import numpy as np
import pandas as pd

d = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "../../results/20261016_error/error_sim.csv")
pd.set_option("display.width", 230)
g = d.groupby(["hl", "window"]); EST = ("mle", "fixed", "joint", "exact")
kt = g.kT.first().round(1)

print("1. median log error of kappa (bias; + = reversion overstated) and of s, by design (kappa*T = reversion times in the window)")
print(pd.concat([kt] + [g[f"{e}_lk"].median().rename(f"{e}:k") for e in EST] + [g[f"{e}_ls"].median().rename(f"{e}:s") for e in EST], axis=1).round(2).to_string())

print("\n2. median |m* error| (share of true m*), and median signed error")
print(pd.concat([kt] + [g[f"{e}_mstar"].apply(lambda s: s.abs().median()).rename(f"|{e}|") for e in EST]
                + [g[f"{e}_mstar"].median().rename(e) for e in EST], axis=1).round(2).to_string())

print("\n3. the coupling s = sigma_d / sqrt(1 - e^{-2 kappa}): slope of log s error on log kappa error, and spread of the daily-vol error")
for e in ("mle", "joint", "exact"):
    b = np.polyfit(d[f"{e}_lk"], d[f"{e}_ls"], 1)[0]
    print(f"   {e:6s} slope {b:+.2f}   sd(log sigma_d error) {d[f'{e}_lsd'].std():.3f}   sd(log kappa error) {d[f'{e}_lk'].std():.2f}   "
          f"sd(log s error) {d[f'{e}_ls'].std():.2f}")

print("\n4. centre error (units of s): sd of the MLE / window-mean centre vs the OU theory sqrt(2/(kappa T)); joint posterior sd(mu)")
print(pd.concat([kt, g.mle_mu.std().rename("sd mle mu"), g.fixed_mu.std().rename("sd window mean"),
                 np.sqrt(2 / kt).rename("theory"), g.joint_sd_mu.median().rename("post sd(mu)"),
                 g.exact_sd_mu.median().rename("exact post sd(mu)")], axis=1).round(2).to_string())

print("\n5. coverage of 90% intervals and sampler health: joint (proposal) vs exact likelihood; fixed-centre boundary for reference")
cols = {f"{v}_cov_{q}": f"{v[:5]}:{q}" for v in ("joint", "exact") for q in ("k", "s", "mu", "m", "upper")}
print(pd.concat([kt] + [g[c].mean().rename(n) for c, n in cols.items()] + [g.fixed_upper_cov.mean().rename("fixed:upper"),
                 g.joint_conv.mean().rename("joint conv"), g.exact_conv.mean().rename("exact conv"),
                 g.joint_tail.median().rename("joint P(hl>4x)"), g.exact_tail.median().rename("exact P(hl>4x)")], axis=1).round(2).to_string())

print("\n6. prior width on mu (half-life 20 and 60, window 252): 2 / 5 (proposal) / 10 x s_dev")
w = d[d.window.eq(252) & d.hl.isin([20, 60])]
for v in ("joint_w2", "joint", "joint_w10", "exact"):
    gg = w.groupby("hl")
    print(f"   {v:9s} " + "  ".join(f"hl {h}: |m*err| {gg[f'{v}_mstar'].apply(lambda s: s.abs().median())[h]:.2f}, tail {gg[f'{v}_tail'].median()[h]:.2f}, "
                                   f"conv {gg[f'{v}_conv'].mean()[h]:.2f}, cov m* {gg[f'{v}_cov_m'].mean()[h]:.2f}, upper {gg[f'{v}_cov_upper'].mean()[h]:.2f}"
                                   for h in (20, 60)))

print("\n7. what in a window drives the joint posterior's m* error (rank correlation, within designs pooled)")
from scipy.stats import spearmanr
z = d.assign(abs_drift=d.drift.abs(), abs_mean_err=d.mean_err.abs(), abs_start=d.start_dev.abs())
for v in ("abs_drift", "abs_mean_err", "abs_start", "sd_ratio", "mle_lk"):
    r = [spearmanr(x[v], x.joint_mstar)[0] for _, x in z.groupby(["hl", "window"])]
    print(f"   {v:12s} median rho with joint m* error {np.median(r):+.2f}  (range {min(r):+.2f} .. {max(r):+.2f})")

print("\n8. the gate's U: U vs 0.5 sd(log kappa) (the coupling predicts U ~ sd(log s) ~ 0.5 sd(log kappa) for small cost)")
print(f"   corr(U, sd log kappa) {np.corrcoef(d.joint_U, d.joint_sd_logk)[0, 1]:.2f}; median U / (0.5 sd log kappa) {np.median(d.joint_U / (0.5 * d.joint_sd_logk)):.2f}")
print(pd.concat([kt, g.joint_U.median().rename("median U"), g.joint_U.apply(lambda s: (s <= 0.5).mean()).rename("share U<=0.5"),
                 g.joint_U.apply(lambda s: (s <= 0.25).mean()).rename("share U<=0.25")], axis=1).round(2).to_string())
