"""Toy: does mapping a skewed spread to a unit OU (translation process) pick better bands than plain OU?

Truth: X = h(Y), Y a unit OU, h(y) = (exp(gamma y) - 1)/gamma standardised to mean 0, sd 1 (gamma = 0 is a pure OU).
Because the truth is a known transformed OU, the rate of ANY band pair (a, b) is exact:
    rate(a, b) = (b - a - c) / E[T],  E[T] = (pi/kappa) [erfi(y_b/sqrt2) - erfi(y_a/sqrt2)]   (Bertram cycle a -> b -> a)
so regret against the oracle band pair needs no path simulation. kappa only rescales time, so it cancels in the argmax;
we also score the forecast of the rate, which does depend on kappa.

Arms (each sees one 252-day window; B3 also sees a long history of the same process):
  A   plain OU from the window alone: AR(1) with intercept, symmetric Bertram m*(s_hat)
  AL  plain OU with the SAME long-history information as B3: centre and sd from the long history, kappa from the window.
      This is the fair control for B3: any B3 - AL gap is the shape map, not extra information.
  B2  map from the window's own ranks (the free-form, "fits anything" version)
  B3  map from a 5000-day history (the slow-shape / fast-kappa version); kappa from the window only
"""
import numpy as np
from scipy.special import erfi, ndtr, ndtri
from scipy.signal import lfilter
from ouspread.core.bertram import m_star

KAPPA, C, W, LONG, REPS = np.log(2) / 20, 0.15, 252, 5000, 300   # c is in units of the marginal sd
G = np.linspace(-3, 3, 121)                                       # y-grid for band search
YA, YB = np.meshgrid(G, G, indexing="ij")
rng = np.random.default_rng(0)


def path(n, phi):                                                  # stationary unit AR(1)
    e = rng.standard_normal(n) * np.sqrt(1 - phi ** 2)
    e[0] = rng.standard_normal()
    return lfilter([1], [1, -phi], e)


def make_truth(g):
    if g == 0:
        return (lambda y: y), (lambda x: x)
    z, w = np.polynomial.hermite_e.hermegauss(120); w = w / w.sum()
    m = ((np.exp(g * z) - 1) / g) @ w; sd = np.sqrt((((np.exp(g * z) - 1) / g - m) ** 2) @ w)
    return (lambda y: ((np.exp(g * y) - 1) / g - m) / sd), (lambda x: np.log(np.maximum(1 + g * (x * sd + m), 1e-12)) / g)


def true_rate(a, b, h_inv):                                        # exact rate of band pair (a, b) under the truth
    ya, yb = np.clip(h_inv(a), -6, 6), np.clip(h_inv(b), -6, 6)
    return (b - a - C) * KAPPA / (np.pi * (erfi(yb / np.sqrt(2)) - erfi(ya / np.sqrt(2))))


def best_bands(h, kappa_hat):                                      # argmax over y-grid of profit / cycle time
    HA, HB = h(YA), h(YB)
    cyc = np.pi / kappa_hat * (erfi(YB / np.sqrt(2)) - erfi(YA / np.sqrt(2)))
    r = np.where(YB > YA, (HB - HA - C) / np.where(YB > YA, cyc, 1), -np.inf)
    i = np.unravel_index(np.argmax(r), r.shape)
    return HA[i], HB[i], r[i]                                      # bands in x units, forecast rate


def rank_map(x):                                                   # y -> x by empirical quantile; x -> y by rank
    xs = np.sort(x); p = (np.arange(len(xs)) + 0.5) / len(xs)
    return (lambda y: np.interp(ndtr(y), p, xs)), (lambda v: ndtri(np.clip(np.searchsorted(xs, v) / len(xs) + .5 / len(xs), 1e-4, 1 - 1e-4)))


def kappa_y(y):                                                    # unit-scale AR(1), no intercept
    return -np.log(np.clip((y[:-1] @ y[1:]) / (y[:-1] @ y[:-1]), 1e-3, 0.9999))


def run(g):
    h, h_inv = make_truth(g); phi = np.exp(-KAPPA)
    a0, b0, _ = best_bands(h, KAPPA); r0 = true_rate(a0, b0, h_inv)
    out = {k: [] for k in ["A", "AL", "B2", "B3"]}; fc = {k: [] for k in out}
    for _ in range(REPS):
        x = h(path(W, phi)); xl = h(path(LONG, phi))
        # A: plain OU
        p1, p0 = np.polyfit(x[:-1], x[1:], 1); p1 = np.clip(p1, 1e-3, 0.9999)
        mu = p0 / (1 - p1) if p1 < 0.99 else x.mean(); s = max(np.std(x[1:] - p1 * x[:-1]) / np.sqrt(1 - p1 ** 2), 1e-3)
        for k, mu_, s_ in (("A", mu, s), ("AL", xl.mean(), xl.std())):
            z = (x - mu_) / s_; kA = kappa_y(z) if k == "AL" else -np.log(p1)
            m = float(m_star(s_, C)); a, b = mu_ - m, mu_ + m
            fa = (b - a - C) * kA / (np.pi * (erfi((b - mu_) / np.sqrt(2) / s_) - erfi((a - mu_) / np.sqrt(2) / s_)))
            out[k].append(true_rate(a, b, h_inv) / r0); fc[k].append(fa / true_rate(a, b, h_inv))
        # B2 / B3: map, fit kappa on the mapped window, search bands in y-space
        for k, src in (("B2", x), ("B3", xl)):
            hm, him = rank_map(src); kk = kappa_y(him(x)); a, b, f = best_bands(hm, kk)
            out[k].append(true_rate(a, b, h_inv) / r0); fc[k].append(f / true_rate(a, b, h_inv))
    return {k: np.array(v) for k, v in out.items()}, {k: np.array(v) for k, v in fc.items()}


print(f"half-life 20d, window {W}d, c = {C} sd, {REPS} windows; truth skew via gamma (gamma=0 is pure OU)")
print("regret = rate achieved / oracle rate (higher is better); forecast = predicted rate / true rate (1 is unbiased)\n")
print(f"{'gamma':>6} {'arm':>4} | {'regret med':>10} {'mean':>6} {'p10':>6} | {'forecast med':>12} {'p90':>6}")
for g in [0.0, 0.3, 0.6]:
    r, f = run(g)
    for k in r:
        print(f"{g:6.1f} {k:>4} | {np.median(r[k]):10.3f} {r[k].mean():6.3f} {np.percentile(r[k], 10):6.3f} | {np.median(f[k]):12.2f} {np.percentile(f[k], 90):6.2f}")
    for k, lab in (("A", "B3 - A (info + map)"), ("AL", "B3 - AL (map only)")):
        d = r["B3"] - r[k]; print(f"{'':6} {lab}: mean regret gain {d.mean():+.3f} (se {d.std() / np.sqrt(len(d)):.3f})")
    print()
