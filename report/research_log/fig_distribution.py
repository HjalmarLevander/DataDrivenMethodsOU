"""Illustration only (synthetic OU window): posterior over (log kappa, log s), Metropolis-Hastings samples, and the induced distribution of the optimal entry m*."""
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.special import dawsn
from scipy.optimize import brentq
rng = np.random.default_rng(3); L, HL, S, C = 252, 20.0, 0.02, 0.003
k0 = np.log(2)/HL; ph = np.exp(-k0); x = np.empty(L+1); x[0] = rng.normal(0, S)
for t in range(L): x[t+1] = ph*x[t] + rng.normal(0, S*np.sqrt(1-ph**2))
a, b = x[:-1], x[1:]; Saa, Sab, Sbb = a@a, a@b, b@b
def logpost(lk, ls):                                   # exact OU transition likelihood (sufficient stats) + weak priors
    p = np.exp(-np.exp(lk)); v = np.exp(2*ls)*(1-p**2)
    return -0.5*(L*np.log(2*np.pi*v) + (Sbb - 2*p*Sab + p**2*Saa)/v) - 0.5*((lk-np.log(np.log(2)/30))/1.2)**2 - 0.5*((ls-np.log(x.std()))/1.0)**2
def mstar(s, c=C): return brentq(lambda m: m - c/2 - np.sqrt(2)*s*dawsn(m/(np.sqrt(2)*s)), c/2+1e-12, 50*s)
# Metropolis-Hastings, random walk on (log kappa, log s)
th = np.array([np.log(np.log(2)/30), np.log(x.std())]); lp = logpost(*th); chain = [th.copy()]
for i in range(6000):
    prop = th + np.array([0.35, 0.12])*rng.standard_normal(2); lq = logpost(*prop)
    if np.log(rng.random()) < lq - lp: th, lp = prop, lq
    chain.append(th.copy())
ch = np.array(chain[1000:]); allc = np.array(chain)
g1, g2 = np.meshgrid(np.linspace(-6, -1.2, 160), np.linspace(np.log(S)-0.9, np.log(S)+0.9, 160)); Z = np.vectorize(logpost)(g1, g2)
ph_hat = (a@b)/(a@a); k_hat, s_hat = -np.log(ph_hat), np.std(b - ph_hat*a)/np.sqrt(1-ph_hat**2)
ms = np.array([mstar(np.exp(s)) for s in ch[::5, 1]])
fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.25), gridspec_kw={"width_ratios": [1, 1, 1]})
for A in ax[:2]:
    A.contour(g1, g2, np.exp(Z - Z.max()), levels=[0.05, 0.2, 0.5, 0.8], colors="#2a78d6", linewidths=0.7)
    A.plot(np.log(k0), np.log(S), "k*", ms=7, label="true"); A.plot(np.log(k_hat), np.log(s_hat), "x", color="#eb6834", ms=6, mew=1.5, label="plug-in MLE")
    A.set_xlabel(r"$\log\kappa$"); A.set_ylabel(r"$\log s$"); A.tick_params(labelsize=7)
ax[0].set_title("(a) Posterior surface $p(\\kappa,s\\mid D)$", fontsize=7.5, loc="left"); ax[0].legend(fontsize=6, frameon=False, loc="lower right")
ax[1].plot(allc[:60, 0], allc[:60, 1], "-", color="#898781", lw=0.6); ax[1].scatter(ch[::10, 0], ch[::10, 1], s=2, color="#2a78d6", alpha=0.5)
ax[1].set_title("(b) Metropolis--Hastings samples", fontsize=7.5, loc="left")
ax[2].hist(ms, bins=35, color="#2a78d6", alpha=0.7); lo, hi = np.percentile(ms, [5, 95])
ax[2].axvline(mstar(S), color="k", lw=1, label="true $m^*$"); ax[2].axvline(mstar(s_hat), color="#eb6834", lw=1.2, label="plug-in $m^*$")
ax[2].axvspan(lo, hi, color="#2a78d6", alpha=0.12); ax[2].set_xlabel("entry threshold $m^*$"); ax[2].set_yticks([]); ax[2].tick_params(labelsize=7)
ax[2].set_title(f"(c) $p(m^*\\mid D)$, NSR = {ms.std()/ms.mean():.2f}", fontsize=7.5, loc="left"); ax[2].legend(fontsize=6, frameon=False)
for A in ax: A.spines[["top", "right"]].set_visible(False)
fig.tight_layout(pad=0.4); fig.savefig("fig_distribution.pdf"); print("true m*=%.4f plug-in m*=%.4f  90%% interval [%.4f, %.4f]  NSR=%.2f  accept-rate check n=%d" % (mstar(S), mstar(s_hat), lo, hi, ms.std()/ms.mean(), len(ch)))
