"""Toy 2: no profit. Does the map x -> y (Gaussianise) -> fit OU -> back to x behave, and do the diagnostics catch non-OU paths?

For each scenario (half-life 20d; one path = 2000-day history, 252-day window, 252-day hold-out):
  A   plain OU on the window: z = (x - mean)/sd, kappa from the AR(1) on x
  B2  shape map from the window's own ranks (free-form)
  B3  shape map from the 2000-day history, kappa from the window
Reported per arm (medians over windows):
  kappa_hat / kappa   : recovery of the true latent reversion speed (1 = right; rw has kappa = 0, so we print kappa_hat x 252)
  k5 / k1             : dynamics check, kappa implied by the lag-5 vs lag-1 autocorrelation (1 for a true OU; noisy at n=252)
  KS(hold-out)        : distance of the mapped HOLD-OUT days from N(0,1) -- does the fitted map still gaussianise unseen data
  round-trip err      : x -> y -> x on the hold-out, in sd units (map arms only; large = hold-out falls outside what the map saw)
"""
import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import kstest
from scipy.signal import lfilter

K, W, H, REPS = np.log(2) / 20, 252, 2000, 300
rng = np.random.default_rng(1)
PHI = np.exp(-K)


def ou(n):
    e = rng.standard_normal(n) * np.sqrt(1 - PHI ** 2); e[0] = rng.standard_normal()
    return lfilter([1], [1, -PHI], e)


def skew(g):
    z, w = np.polynomial.hermite_e.hermegauss(120); w = w / w.sum(); f = lambda y: (np.exp(g * y) - 1) / g
    m = f(z) @ w; sd = np.sqrt(((f(z) - m) ** 2) @ w)
    return lambda n: (f(ou(n)) - m) / sd


def volvar(n):                                          # linear drift, volatility grows with |x|: not a transformed OU
    x = np.zeros(n); e = rng.standard_normal(n)
    for t in range(n - 1): x[t + 1] = (1 - K) * x[t] + 0.1 * (1 + 0.8 * abs(x[t])) * e[t]
    return x


SCEN = {"OU": (lambda n: ou(n), K), "skew .3": (skew(.3), K), "skew .6": (skew(.6), K),
        "vol-vol": (volvar, K), "obs noise": (lambda n: ou(n) + 0.5 * rng.standard_normal(n), K),
        "random walk": (lambda n: np.cumsum(rng.standard_normal(n)), None)}


def cdf_map(src):                                       # forward x -> y, back y -> x, from a reference sample
    xs = np.sort(src); p = (np.arange(len(xs)) + 0.5) / len(xs)
    return (lambda v: ndtri(np.interp(v, xs, p))), (lambda y: np.interp(ndtr(y), p, xs))


def het(y):                                             # corr(residual^2, y^2): ~0 if the conditional variance is flat
    ph = (y[:-1] @ y[1:]) / (y[:-1] @ y[:-1]); r = y[1:] - ph * y[:-1]
    return np.corrcoef(r ** 2, y[:-1] ** 2)[0, 1]


def acf_k(y, demean=True):                              # kappa from lag-1, and lag-5 relative to lag-1
    y = y - y.mean() if demean else y; r = lambda l: (y[:-l] @ y[l:]) / (y @ y)
    r1, r5 = r(1), r(5)
    return (-np.log(r1), -np.log(r5) / 5) if r1 > 0 and r5 > 0 else (np.nan, np.nan)


def run(name, gen, ktrue):
    rows = {a: {"k": [], "r": [], "ks": [], "rt": [], "h": []} for a in ("A", "B2", "B3")}
    for _ in range(REPS):
        x = gen(H + 2 * W) if ktrue else gen(2 * W)
        hist, win, hold = (x[:H], x[H:H + W], x[H + W:]) if ktrue else (None, x[:W], x[W:])
        for a in rows:
            if a == "B3" and hist is None: continue
            if a == "A":
                mu, sd = win.mean(), win.std(); y, yh = (win - mu) / sd, (hold - mu) / sd
                p1 = np.clip(np.polyfit(win[:-1], win[1:], 1)[0], 1e-3, .9999); k = -np.log(p1); rt = np.nan
            else:
                f, b = cdf_map(win if a == "B2" else hist); y, yh = f(win), f(hold)
                rt = np.mean(np.abs(b(yh) - hold)) / win.std()
            dm = a != "B3"; k1, k5 = acf_k(y, dm)             # B3: centre is known from history, so do not re-estimate it
            if a != "A": k = k1
            rows[a]["k"].append(k); rows[a]["r"].append(k5 / k1); rows[a]["ks"].append(kstest(yh, "norm").statistic); rows[a]["rt"].append(rt); rows[a]["h"].append(het(y))
    for a, v in rows.items():
        if not v["k"]: continue
        k = np.array(v["k"]); kk = np.nanmedian(k) / ktrue if ktrue else np.nanmedian(k) * 252
        q = np.nanpercentile(k, [25, 75]) / ktrue if ktrue else np.nanpercentile(k, [25, 75]) * 252
        print(f"{name:>12} {a:>3} | {kk:6.2f} [{q[0]:5.2f},{q[1]:5.2f}] | {np.nanmedian(v['r']):5.2f} | {np.median(v['ks']):6.3f} | {np.nanmedian(v['rt']):6.3f} | {np.median(v['h']):5.2f}")


print(f"half-life 20d, {REPS} windows each. kappa col: median [IQR] of kappa_hat/kappa (random walk: kappa_hat x 252 instead)\n")
print(f"{'scenario':>12} {'arm':>3} | {'kappa_hat/kappa':>20} | {'k5/k1':>5} | {'KS hold':>6} | {'round-trip':>6} | {'het':>5}")
for n, (g, kt) in SCEN.items(): run(n, g, kt)
