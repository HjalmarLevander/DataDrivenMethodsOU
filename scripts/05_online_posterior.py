"""Stage 5 (extension): how fast does the online OU posterior find the true parameters?

A  stable OU, expanding window: per day, is the truth inside the 90% interval (calibration), and how long until the
   posterior median settles for good within 0.5 s of the true centre and within 25% of the true half-life.
B  rolling 252-day window, the centre jumps by 2 s on day 1000: how long until the median is back within 0.5 s.
Output: results/extension/tables/online_*.csv, figures/online_*.png
"""
import numpy as np
import pandas as pd

from project import paths
from project import plotting as P
from project.online import OnlineOU

P_, T, ND, EVERY, LOG2 = 300, 2000, 400, 5, np.log(2)
rng = np.random.default_rng(0)


def ou_paths(hl, mu, s=1.0):
    """Exact daily OU on P_ paths; mu is an array of length T (the centre may move)."""
    phi = np.exp(-LOG2 / hl)
    x = np.empty((P_, T))
    x[:, 0] = mu[0] + s * rng.standard_normal(P_)
    for t in range(1, T):
        x[:, t] = mu[t] + phi * (x[:, t - 1] - mu[t]) + s * np.sqrt(1 - phi ** 2) * rng.standard_normal(P_)
    return x


def track(x, window=None):
    """Posterior summaries every EVERY days, using data up to and including day t."""
    est, out = OnlineOU(P_), []
    for t in range(1, T):
        est.add(x[:, t - 1], x[:, t])
        if window and t > window:
            est.drop(x[:, t - window - 1], x[:, t - window])
        if t >= 10 and t % EVERY == 0:
            k, s, mu = est.draws(ND, rng)
            hl = LOG2 / k
            q = lambda v, p: np.nanquantile(v, p, axis=1)
            out.append(dict(t=t, mu=(q(mu, .5), q(mu, .05), q(mu, .95), np.nanstd(mu, 1)),
                            hl=(q(hl, .5), q(hl, .05), q(hl, .95), np.nanstd(hl, 1)),
                            no_reversion=np.isnan(k).mean(1)))
    return out


def settle(t, ok):
    """First day after which ok stays True on that path (inf if it is False at the end)."""
    bad = ~ok
    idx = len(t) - 1 - np.argmax(bad[::-1], 0)                      # last bad index per path
    return np.where(~bad.any(0), t[0], np.where(bad[-1], np.inf, t[np.minimum(idx + 1, len(t) - 1)]))


def stable():
    rows, curves = [], {}
    for hl_true in (5, 20, 60):
        tr = track(ou_paths(hl_true, np.zeros(T)))
        t = np.array([r["t"] for r in tr])
        get = lambda k, i: np.array([r[k][i] for r in tr])               # (days, paths)
        mu_ok, hl_ok = np.abs(get("mu", 0)) <= 0.5, np.abs(get("hl", 0) / hl_true - 1) <= 0.25
        cov_mu = ((get("mu", 1) <= 0) & (0 <= get("mu", 2))).mean(1)
        cov_hl = ((get("hl", 1) <= hl_true) & (hl_true <= get("hl", 2))).mean(1)
        in_half_sd = (np.abs(get("mu", 0)) <= 0.5 * get("mu", 3)).mean(1)
        sm, sh = settle(t, mu_ok), settle(t, hl_ok)
        rows.append(dict(half_life=hl_true, settle_mu_median=np.median(sm), settle_hl_median=np.median(sh),
                         never_settled_hl=np.isinf(sh).mean(), cover90_mu=cov_mu[t >= 250].mean(),
                         cover90_hl=cov_hl[t >= 250].mean(), truth_within_half_posterior_sd=in_half_sd[t >= 250].mean(),
                         no_reversion_share_day30=np.array([r["no_reversion"] for r in tr])[t == 30].mean()))
        curves[hl_true] = (t, cov_mu, cov_hl, mu_ok.mean(1), hl_ok.mean(1))
    return pd.DataFrame(rows), curves


def jump(hl_true=20, window=252, t0=1000, size=2.0):
    mu = np.where(np.arange(T) >= t0, size, 0.0)
    tr = track(ou_paths(hl_true, mu), window)
    t = np.array([r["t"] for r in tr])
    med = np.array([r["mu"][0] for r in tr])
    after = t >= t0
    ok = np.abs(med[after] - size) <= 0.5
    lag = np.where(ok.any(0), t[after][np.argmax(ok, 0)] - t0, np.inf)        # first day within 0.5 s
    later = t[after] >= t0 + window                                         # window holds only new-regime data
    return dict(half_life=hl_true, window=window, jump_in_s=size, first_within_median=np.median(lag),
                first_within_p90=np.quantile(lag, .9), share_within_after_refresh=ok[later].mean()),(t, np.median(med, 1), np.quantile(med, .1, 1), np.quantile(med, .9, 1))


if __name__ == "__main__":
    paths.ensure()
    A, curves = stable()
    A.round(3).to_csv(paths.EXT_T / "online_stable.csv", index=False)
    print("A: stable OU, expanding window (days)\n", A.round(3).to_string(index=False))
    B = [jump(window=w) for w in (60, 126, 252)]
    Bt = pd.DataFrame([b[0] for b in B])
    Bt.to_csv(paths.EXT_T / "online_jump.csv", index=False)
    print("\nB: centre jumps 0 -> 2 s on day 1000, rolling window (days to get within 0.5 s)\n", Bt.to_string(index=False))

    fig, ax = P.axes(3)
    for hl, (t, cm, ch, mo, ho) in curves.items():
        ax[0].plot(t, cm, label=f"hl {hl}: mu"); ax[0].plot(t, ch, "--", label=f"hl {hl}: half-life")
        ax[1].plot(t, ho, label=f"hl {hl}")
    ax[0].axhline(.9, color="k", lw=.6); ax[0].set(title="90% interval coverage", xlabel="days of data", ylim=(0, 1))
    ax[0].legend(fontsize=7)
    ax[1].set(title="share of paths with median half-life within 25%", xlabel="days of data", ylim=(0, 1)); ax[1].legend()
    for (row, (t, m, lo, hi)) in B:
        ax[2].plot(t, m, label=f"window {row['window']}"); ax[2].fill_between(t, lo, hi, alpha=.15)
    ax[2].axhline(2, color="k", lw=.6); ax[2].set(title="centre jump 0 -> 2 s (median, 10-90%)", xlabel="day"); ax[2].legend()
    P.save(fig, paths.EXT_F / "online_posterior.png")
