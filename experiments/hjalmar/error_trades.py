"""Which variables explain the development-period trading error?  2010-2017 only, MLE policy, c = $0.05.

Every baseline trade (results/20261015_230722_proposal_dev/trades.csv, recorded with the posterior gate) is joined with:
  predicted   the OU model's expected gain over the trade's actual holding: q (mu_e - entry)(1 - e^{-kappa_hat * held})
  hl_mle      MLE half-life at the anchor; sigma_win = daily-change sd inside the 252-day window
  vol_ratio   daily-change sd DURING the trade / sigma_win  (term structure of volatility: the window is mostly the
              contract's deferred life, the trade its front life)
  depth       |S_signal - mu_e| / s0_e and in units of m0_e;  left = sessions to deadline at the signal
  posterior   median half-life, sd(log kappa), sd(mu)/s0, P(half-life > 120d), p, U  (from the run's MCMC cache)
Prints: model-vs-realised calibration, P&L by exit reason, the variables' relation to realised gross, the volatility
mismatch, and checks of two approximations that explain the gate (U ~ sd(log s), p ~ Phi(z)).
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

from ouspread.core.bertram import m_star
from ouspread.data.pull import pair_panel
from ouspread.models.mcmc.metropolis import JointMLE

RES = Path(sys.argv[1] if len(sys.argv) > 1 else "../../results/20261015_230722_proposal_dev")
CACHE = Path("../../data/cache")


def enrich(kind, tr):
    P = pair_panel(kind); S = {M: g.set_index("date") for M, g in P.groupby("M")}
    post = pickle.loads((CACHE / f"mcmc_{kind}_w252_s0.pkl").read_bytes())
    rows = []
    for _, t in tr.iterrows():
        M, at = pd.Period(t.M, "M"), pd.Timestamp(t.anchor); s = S[M]
        w = s[s.index <= at].iloc[-252:]; y, g = w.level.values, w.gap.values
        m = JointMLE().fit(y, None, g); k = float(m.kappa[0])
        life = s[(s.index >= pd.Timestamp(t.fill)) & (s.index <= pd.Timestamp(t.exit_fill))].level.values
        sig_w, sig_t = np.std(np.diff(y)), (np.std(np.diff(life)) if len(life) > 2 else np.nan)
        pp = post[(M, at)]; ms = m_star(pp["s"], 0.05); hlp = np.log(2) / pp["kappa"]
        z = (abs(t.S_signal - np.median(pp["mu"])) - np.median(ms)) / np.sqrt(np.var(pp["mu"]) + np.var(ms))
        rows.append(dict(kind=kind, year=pd.Timestamp(t.signal).year, month=pd.Timestamp(t.signal).month,
                         predicted=t.q * (t.mu_e - t.entry) * (1 - np.exp(-k * t.held)), hl_mle=np.log(2) / k, sigma_win=sig_w,
                         vol_ratio=sig_t / sig_w, stop_in_daily=4 * t.s0_e / sig_w, depth_s=abs(t.S_signal - t.mu_e) / t.s0_e,
                         depth_m=abs(t.S_signal - t.mu_e) / t.m0_e, left=int(s.left.get(pd.Timestamp(t.signal), np.nan)),
                         post_hl=float(np.median(hlp)), sd_logk=float(np.std(np.log(pp["kappa"]))), sd_logs=float(np.std(np.log(pp["s"]))),
                         sd_mu=float(np.std(pp["mu"])) / t.s0_e, tail=float(np.mean(hlp > 120)), p_approx=float(norm.cdf(z)),
                         gross=t.gross, net=t.net, exit_reason=t.exit_reason, held=t.held, p=t.p, U=t.U, converged=t.converged))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    tr = pd.read_csv(RES / "trades.csv"); tr = tr[(tr.policy == "mle") & (tr.cost == 0.05)]
    df = pd.concat([enrich(k, tr[tr.spread == k]) for k in ("G", "D")], ignore_index=True)
    df.to_csv(RES.parent / "20261016_error" / "trades_enriched.csv", index=False)
    pd.set_option("display.width", 220)
    print(f"{len(df)} baseline trades\n")
    b = np.polyfit(df.predicted, df.gross, 1)
    print(f"1. model vs realised gross, $/bbl: predicted mean {df.predicted.mean():+.2f}, realised mean {df.gross.mean():+.2f}; "
          f"slope of realised on predicted {b[0]:+.2f} (1 = model right, 0 = no information); corr {np.corrcoef(df.predicted, df.gross)[0, 1]:+.2f}")
    print("\n2. by exit reason:\n" + df.groupby("exit_reason").agg(n=("gross", "size"), mean_gross=("gross", "mean"), total=("gross", "sum"),
          mean_pred=("predicted", "mean"), vol_ratio=("vol_ratio", "median")).round(2).to_string())
    print("\n3. rank correlation with realised gross (and with the model's predicted gross):")
    for v in ("depth_s", "depth_m", "hl_mle", "post_hl", "sd_logk", "sd_mu", "tail", "p", "U", "vol_ratio", "left", "sigma_win"):
        a, pa = spearmanr(df[v], df.gross, nan_policy="omit"); c, _ = spearmanr(df[v], df.predicted, nan_policy="omit")
        print(f"   {v:10s} rho {a:+.2f} (p {pa:.2f})   vs predicted {c:+.2f}")
    print(f"\n4. volatility mismatch: median daily-move sd during trades / in the window = {df.vol_ratio.median():.2f} "
          f"(IQR {df.vol_ratio.quantile(.25):.2f}-{df.vol_ratio.quantile(.75):.2f}); the 4 s0 stop = {df.stop_in_daily.median():.1f} window-daily moves")
    print("   stop rate by vol_ratio tercile: " + str(df.groupby(pd.qcut(df.vol_ratio, 3)).exit_reason.apply(lambda s: round((s == 'stop').mean(), 2)).to_dict()))
    print("   by sessions to deadline at entry:\n" + df.groupby(pd.cut(df.left, [25, 40, 60, 90, 400])).agg(n=("gross", "size"), vol_ratio=("vol_ratio", "median"), gross=("gross", "mean")).round(2).to_string())
    print(f"\n5. the gate: U vs sd(log s): corr {np.corrcoef(df.U, df.sd_logs)[0, 1]:.2f}, median U/sd(log s) {np.median(df.U / df.sd_logs):.2f}; "
          f"sd(log s)/sd(log kappa) median {np.median(df.sd_logs / df.sd_logk):.2f}")
    print(f"   p vs Phi(z) approximation: corr {np.corrcoef(df.p, df.p_approx)[0, 1]:.2f};  median p {df.p.median():.2f}, median depth beyond m0 "
          f"{(df.depth_m - 1).median():+.2f} m0;  median posterior sd of mu {df.sd_mu.median():.2f} s0")
    print("\n6. by year (mean gross, $/bbl):\n" + df.groupby(["kind", "year"]).gross.mean().unstack(0).round(2).to_string())
