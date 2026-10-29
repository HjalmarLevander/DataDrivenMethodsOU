"""Replicate Bertram (2010) on simulated OU paths.

T1   expected cycle time: formula vs simulated cycles
T1b  the small gap in T1 is barrier-checking step size: it vanishes as the step shrinks
T2   optimal band m* vs cost, solved three independent ways
F1-F3  cycle time vs m; return rate vs m (theory and simulation); m*/s vs c/s for two half-lives
"""
import numpy as np
import pandas as pd

from project import models as M
from project import paths
from project import plotting as P

paths.ensure()
cfg = paths.config()
r = cfg["replication"]
s, dt, N, seed = r["s"], r["dt"], r["n_cycles"], cfg["seed"]

rows = []
for kappa in r["kappas"]:
    for j, m in enumerate(r["m_grid"]):
        T = M.cycle_times(kappa, s, m * s, dt, N, seed + j)
        theory = M.expected_cycle_time(m * s, kappa, s)
        rows.append(dict(half_life=np.log(2) / kappa, m_over_s=m, theory=theory,
                         simulated=T.mean(), se=T.std() / np.sqrt(N), rel_err=T.mean() / theory - 1))
T1 = pd.DataFrame(rows)

k20 = np.log(2) / 20
theory = M.expected_cycle_time(0.25 * s, k20, s)
rows = []
for step in (0.04, 0.01, 0.0025, 0.000625):
    T = M.cycle_times(k20, s, 0.25 * s, step, N, 3)
    rows.append(dict(dt=step, rel_err=T.mean() / theory - 1, se=T.std() / np.sqrt(N) / theory))
T1b = pd.DataFrame(rows)

grid = np.linspace(1e-4, 8 * s, 400_001)
rows = []
for c in r["costs"]:
    if c == 0:
        continue
    brute = grid[np.argmax(np.where(2 * grid > c, M.rate(grid, 0.03, s, c), -np.inf))]
    rows.append(dict(c_over_s=c, foc_root=M.m_star_foc(s, c), table=float(M.m_star(s, c)),
                     brute_force=brute))
T2 = pd.DataFrame(rows)

for name, t in (("T1_cycle_time", T1), ("T1b_cycle_time_convergence", T1b), ("T2_m_star_vs_cost", T2)):
    t.round(5).to_csv(paths.REPL_T / f"{name}.csv", index=False)
    print(t.round(4).to_string(index=False), "\n")

fig, ax = P.axes(3)
m = np.linspace(0.05, 2.0, 200)
for kappa in r["kappas"]:
    hl = np.log(2) / kappa
    ax[0].plot(m, M.expected_cycle_time(m * s, kappa, s), label=f"theory, half-life {hl:.0f}")
    t = T1[np.isclose(T1.half_life, hl)]
    ax[0].errorbar(t.m_over_s, t.simulated, 2 * t.se, fmt="o", ms=4)
ax[0].set(xlabel="m / s", ylabel="E[cycle time] (sessions)", yscale="log", title="F1: cycle time")

kappa = r["kappas"][0]
for c in (0.02, 0.1, 0.5):
    ax[1].plot(m, M.rate(m * s, kappa, s, c), label=f"c = {c} s")
    sim = [(2 * b - c) / M.cycle_times(kappa, s, b * s, dt, 1500, 7).mean() for b in r["m_grid"]]
    ax[1].plot(r["m_grid"], sim, "o", ms=4)
    ax[1].axvline(float(M.m_star(s, c)), ls=":", lw=0.8)
ax[1].set(xlabel="m / s", ylabel="net return per session", title="F2: return rate (dots: simulated)")

costs = np.exp(np.linspace(np.log(1e-3), np.log(3), 100))
for kappa, style in zip(r["kappas"], ("-", "--")):
    ax[2].plot(costs, [M.m_star_foc(s, c) for c in costs], style,
               label=f"half-life {np.log(2) / kappa:.0f}")
ax[2].set(xscale="log", xlabel="c / s", ylabel="m* / s", title="F3: optimal band vs cost")
for a in ax:
    a.legend(fontsize=8)
P.save(fig, paths.REPL_F / "F1_F3_bertram.png")

# ---- cycle-time variance (Siegert recursion) and the Sharpe-maximising band
rows = []
for kappa in r["kappas"]:
    for j, m in enumerate(r["m_grid"]):
        ET, VT = M.cycle_time_moments(m * s, kappa, s)
        T = M.cycle_times(kappa, s, m * s, 0.0025, N, seed + 50 + j)
        rows.append(dict(half_life=np.log(2) / kappa, m_over_s=m, mean_erfi=M.expected_cycle_time(m * s, kappa, s),
                         mean_siegert=ET, sd_siegert=np.sqrt(VT), sd_simulated=T.std(), se_sd=T.std() / np.sqrt(2 * N)))
T3 = pd.DataFrame(rows)

kappa, c = r["kappas"][0], 0.1 * s
rows = [dict(rf_per_session=rf, m_star_sharpe=M.m_star_sharpe(kappa, s, c, rf), m_star_return=float(M.m_star(s, c)),
             sharpe_at_optimum=M.sharpe(M.m_star_sharpe(kappa, s, c, rf), kappa, s, c, rf))
        for rf in (0.0, 0.0005, 0.001, 0.002)]
T4 = pd.DataFrame(rows)
for name, t in (("T3_cycle_time_variance", T3), ("T4_m_star_sharpe", T4)):
    t.round(5).to_csv(paths.REPL_T / f"{name}.csv", index=False)
    print(t.round(4).to_string(index=False), "\n")

fig, ax = P.axes(1)
m = np.linspace(0.06, 2.5, 120)
for rf in (0.0, 0.001, 0.002):
    ax.plot(m, [M.sharpe(b * s, kappa, s, c, rf) for b in m], label=f"rf = {rf} per session")
ax.axvline(float(M.m_star(s, c)), ls=":", color="k", lw=0.8, label="return-maximising m*")
ax.set(xlabel="m / s", ylabel="Sharpe per unit time", title=f"F4: Sharpe vs band (c = {c} s, half-life 20)")
ax.legend(fontsize=8)
P.save(fig, paths.REPL_F / "F4_sharpe.png")
