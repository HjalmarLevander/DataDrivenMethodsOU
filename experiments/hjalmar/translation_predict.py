"""Toy 3: how well does the fitted OU predict unseen days, and how well are its parameters recovered?  No profit.

One path = 2000-day history, 252-day window (fit), 252-day hold-out (never seen). Forecast x[t+h] for hold-out days t, h = 1, 5, 20.
Forecasters (all use the conditional mean, which minimises RMSE):
  RW      x_t                                         (no model)
  A       plain OU fitted on the window: mu + phi^h (x_t - mu)
  AL      plain OU, centre/sd from the history, phi from the window     (fair control for B3: same information, no map)
  B3      mapped OU: shape map from the history, phi from the window    E[h(Y_{t+h}) | y_t] by Gauss-Hermite
  ORACLE  true shape and true kappa (only where the truth is a transformed OU)   <- the floor no fitted model can beat
Score: RMSE / sd of x (1 = as bad as always predicting the mean), averaged over windows. Lower is better.
"""
import numpy as np
from scipy.special import ndtr, ndtri
from scipy.signal import lfilter

K, W, H, REPS, HZ = np.log(2) / 20, 252, 2000, 300, (1, 5, 20)
rng = np.random.default_rng(2)
PHI = np.exp(-K)
GZ, GW = np.polynomial.hermite_e.hermegauss(24); GW = GW / GW.sum()


def ou(n):
    e = rng.standard_normal(n) * np.sqrt(1 - PHI ** 2); e[0] = rng.standard_normal()
    return lfilter([1], [1, -PHI], e)


def skew(g):                                              # returns (generator, true shape function h)
    z, w = np.polynomial.hermite_e.hermegauss(120); w = w / w.sum(); f = lambda y: (np.exp(g * y) - 1) / g
    m = f(z) @ w; sd = np.sqrt(((f(z) - m) ** 2) @ w); h = lambda y: (f(y) - m) / sd
    return (lambda n: h(ou(n))), h


def volvar(n):
    x = np.zeros(n); e = rng.standard_normal(n)
    for t in range(n - 1): x[t + 1] = (1 - K) * x[t] + 0.1 * (1 + 0.8 * abs(x[t])) * e[t]
    return x


def cdf_map(src):
    xs = np.sort(src); p = (np.arange(len(xs)) + 0.5) / len(xs)
    return (lambda v: ndtri(np.interp(v, xs, p))), (lambda y: np.interp(ndtr(y), p, xs))


def phi_of(y):                                            # AR(1) coefficient without intercept (centre assumed known), clipped
    return np.clip((y[:-1] @ y[1:]) / (y[:-1] @ y[:-1]), 1e-3, 0.9999)


def mapped_fc(y, ph, h, hz):                              # E[h(Y_{t+hz}) | y_t] for each t, Y_{t+hz} | y_t ~ N(ph^hz y_t, 1 - ph^{2 hz})
    return (h(ph ** hz * y[:, None] + np.sqrt(1 - ph ** (2 * hz)) * GZ[None, :]) * GW[None, :]).sum(1)


def rmse(f, x, hz, sd):                                   # f[t] forecasts x[t+hz]
    return np.sqrt(np.mean((f[:-hz] - x[hz:]) ** 2)) / sd


SCEN = {"OU": (lambda n: ou(n), lambda y: y), "skew .3": skew(.3), "skew .6": skew(.6), "vol-vol": (volvar, None),
        "obs noise": (lambda n: ou(n) + 0.5 * rng.standard_normal(n), None)}
print(f"half-life 20d, {REPS} windows; hold-out RMSE / sd (lower is better)\n")
print(f"{'scenario':>10} {'h':>3} | {'RW':>6} {'A':>6} {'AL':>6} {'B3':>6} {'ORACLE':>6} | B3-AL (se)")
rec = {}
for name, (gen, htrue) in SCEN.items():
    R = {(a, hz): [] for a in ("RW", "A", "AL", "B3", "OR") for hz in HZ}; P = {"muA": [], "sA": []}
    for _ in range(REPS):
        x = gen(H + 2 * W); hist, win, hold = x[:H], x[H:H + W], x[H + W:]; sd = hist.std()
        mu, s = win.mean(), win.std(); pA = np.clip(np.polyfit(win[:-1], win[1:], 1)[0], 1e-3, .9999)
        P["muA"].append((mu - hist.mean()) / sd); P["sA"].append(s / sd)
        f, b = cdf_map(hist); pB = phi_of(f(win)); yh = f(hold)
        pL = phi_of((win - hist.mean()) / sd); zh = (hold - hist.mean()) / sd
        for hz in HZ:
            R["RW", hz].append(rmse(hold, hold, hz, sd))
            R["A", hz].append(rmse(mu + pA ** hz * (hold - mu), hold, hz, sd))
            R["AL", hz].append(rmse(hist.mean() + sd * pL ** hz * zh, hold, hz, sd))
            R["B3", hz].append(rmse(mapped_fc(yh, pB, b, hz), hold, hz, sd))
            if htrue is not None:
                hinv_y = f(hold)                          # oracle needs the TRUE y; recover it from the true map by inverting on a fine grid
                g = np.linspace(-7, 7, 20001); yt = np.interp(hold, htrue(g), g)
                R["OR", hz].append(rmse(mapped_fc(yt, PHI, htrue, hz), hold, hz, sd))
    for hz in HZ:
        m = {a: np.mean(R[a, hz]) for a in ("RW", "A", "AL", "B3")}; o = np.mean(R["OR", hz]) if R["OR", hz] else np.nan
        d = np.array(R["B3", hz]) - np.array(R["AL", hz])
        print(f"{name:>10} {hz:3d} | {m['RW']:6.3f} {m['A']:6.3f} {m['AL']:6.3f} {m['B3']:6.3f} {o:6.3f} | {d.mean():+.4f} ({d.std() / np.sqrt(REPS):.4f})")
    if name in ("OU", "skew .3", "skew .6"): rec[name] = (np.median(P["muA"]), np.percentile(P["muA"], [25, 75]), np.median(P["sA"]), np.percentile(P["sA"], [25, 75]))
print("\nParameter recovery from the 252-day window alone (A), relative to the history's marginal (truth), median [IQR]:")
for n, (mm, mq, sm, sq) in rec.items():
    print(f"{n:>10}: centre error {mm:+.2f} sd [{mq[0]:+.2f},{mq[1]:+.2f}]   scale ratio {sm:.2f} [{sq[0]:.2f},{sq[1]:.2f}]")
