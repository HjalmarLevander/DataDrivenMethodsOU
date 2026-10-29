"""What separates the z >= 2 rule's winners from its losers?  Every z2 trade, with what the model knew at entry.

Feature list fixed before running (DECISIONS 2026-10-21), oriented so that HIGHER is the hypothesis "more likely to win":
  p           posterior boundary agreement in the trade's direction
  -U          minus the threshold's noise-to-signal ratio
  -sd_mu      minus the posterior sd of the centre / s0 (centre certainty)
  post_z      |S - posterior median centre| / posterior sd of the centre (distance in the posterior's own units)
  zscore      |S - MLE centre| / window sd (depth by the brute rule's own measure)
  -hl_post    minus the posterior median half-life (faster reversion)
  -hl_mle     minus the MLE half-life
  fade        how far the trade fades the last 20 sessions' move, in window sds (positive = betting against a recent run)
  carry       the trade's alignment with the curve, q * (F_next - F_held) / window sd (positive = the curve pays the trade to hold)
  -vol_ratio  minus last-20-day vol / window vol (calmer than the fitted window)
  left        sessions to the delivery deadline at entry
  long        1 for a long, 0 for a short
For each: AUC for "won" (0.5 = no information; > 0.5 = the hypothesis direction), a permutation p-value (2000 shuffles), and the same
AUC on 2006-10..2009-12 as a check. Development 2010-2017 and pre-sample trades are reported separately and pooled across spreads.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from ouspread.backtest.proposal import POLICIES, Config, Fits, gate_stats, run

cfg, rng = Config(), np.random.default_rng(42)
FEATS = ["p", "-U", "-sd_mu", "post_z", "zscore", "-hl_post", "-hl_mle", "fade", "carry", "-vol_ratio", "left", "long"]


def features(f, tr):
    rows = []
    for _, t in tr.iterrows():
        M, at, S, q = t.M, t.anchor, t.S_signal, int(t.q); mu, s, k, sd = f.mle(M, at); post = f.mcmc(M, at); g = gate_stats(post, S, cfg.cost)
        ser = f.series[M].level; past = ser[ser.index <= t.signal].values
        nxt = f.series.get(M + 1); fn = nxt.level.get(t.signal, np.nan) if nxt is not None else np.nan
        rows.append({"won": t.net > 0, "net": t.net, "p": g["p_buy"] if q > 0 else g["p_sell"], "-U": -g["U"], "-sd_mu": -np.std(post["mu"]) / s,
                     "post_z": abs(S - np.median(post["mu"])) / np.std(post["mu"]), "zscore": abs(S - mu) / sd,
                     "-hl_post": -np.median(np.log(2) / post["kappa"]), "-hl_mle": -np.log(2) / k,
                     "fade": -q * (past[-1] - past[-21]) / sd, "carry": q * (fn - S) / sd, "-vol_ratio": -t.vol_ratio,
                     "left": int(f.series[M].left[t.signal]), "long": float(q > 0)})
    return pd.DataFrame(rows)


def auc(x, y):
    x, y = np.asarray(x, float), np.asarray(y, bool); ok = np.isfinite(x); x, y = x[ok], y[ok]
    if y.all() or not y.any():
        return np.nan
    r = pd.Series(x).rank().values
    return (r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())


def perm_p(x, y, n=2000):
    a = auc(x, y); null = np.array([auc(x, rng.permutation(y)) for _ in range(n)])
    return float(np.mean(np.abs(null - 0.5) >= abs(a - 0.5)))


frames = []
for kind, name in (("D", "distillate"), ("G", "gasoline")):
    f = Fits(kind, cfg)
    for per, (s, e) in (("dev", ("2010-01-01", "2017-12-31")), ("pre", ("2006-10-01", "2009-12-31"))):
        f.precompute(s, e); _, tr = run(f, POLICIES["z2"], cfg, s, e)
        frames.append(features(f, tr).assign(spread=name, period=per))
    f.save()
df = pd.concat(frames, ignore_index=True); Path("results/20261021_compare_z2").mkdir(parents=True, exist_ok=True)
df.to_csv("results/20261021_compare_z2/z2_features.csv", index=False)

print("z >= 2 trades:", df.groupby(["period", "spread"]).agg(trades=("won", "size"), win_rate=("won", "mean"), total_net=("net", "sum")).round(2).to_string(), sep="\n")
rows = []
for ft in FEATS:
    r = {"feature": ft}
    for lab, d in (("dev D", df[(df.period == "dev") & (df.spread == "distillate")]), ("dev G", df[(df.period == "dev") & (df.spread == "gasoline")]),
                   ("dev both", df[df.period == "dev"]), ("pre both", df[df.period == "pre"])):
        r[f"AUC {lab}"] = auc(d[ft], d.won)
    d = df[df.period == "dev"]; r["perm p (dev both)"] = perm_p(d[ft], d.won)
    w, l = d[d.won][ft].median(), d[~d.won][ft].median(); r["median winners"], r["median losers"] = w, l
    rows.append(r)
pd.set_option("display.width", 230)
print("\nAUC for 'the z >= 2 trade won' (0.5 = no information; > 0.5 = higher value, more wins). 12 features: |AUC - 0.5| needs perm p < 0.004 to clear 5% after Bonferroni.")
print(pd.DataFrame(rows).set_index("feature").round(3).to_string())
