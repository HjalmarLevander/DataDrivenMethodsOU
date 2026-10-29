"""Kalman filter + EM for a slowly moving centre under an OU stretch (DECISIONS 2026-10-24, v2 + amendment).

Per contract (rows in time order, `gap` sessions since the previous row, `first` marks a contract's first row):
    centre   mu_t  = mu_{t-1} + w,              w   ~ N(0, Q gap)
    stretch  chi_t = phi chi_{t-1} + eta,       eta ~ N(0, S2 (1 - phi^2)),  phi = e^{-kappa gap}   (S2 = stationary variance)
    observed X_t   = mu_t + chi_t + v,          v   ~ N(0, R)
kappa is NOT estimated here: it is handed in (the MCMC's posterior median). EM (Shumway-Stoffer, closed-form M-step) solves Q, S2, R,
pooled over every contract passed in. A contract starts diffuse: mu_0 ~ N(X_0, P0), chi_0 ~ N(0, S2). The state is (mu, chi), covariances
are stored as (var mu, cov, var chi). Filtered quantities use data up to the row only; the smoother is used inside EM only.
"""
from __future__ import annotations

import numpy as np
from numba import njit

P0 = 1e6


@njit(cache=True)
def _filter(x, gap, first, kappa, Q, S2, R, p0):
    n = len(x)
    mp, Pp, mf, Pf, ll = np.zeros((n, 2)), np.zeros((n, 3)), np.zeros((n, 2)), np.zeros((n, 3)), 0.0
    for t in range(n):
        if first[t]:
            m0, m1, a, b, c = x[t], 0.0, p0, 0.0, S2
        else:
            phi = np.exp(-kappa * gap[t])
            m0, m1 = mf[t - 1, 0], phi * mf[t - 1, 1]
            a, b, c = Pf[t - 1, 0] + Q * gap[t], phi * Pf[t - 1, 1], phi * phi * Pf[t - 1, 2] + S2 * (1 - phi * phi)
        mp[t, 0], mp[t, 1], Pp[t, 0], Pp[t, 1], Pp[t, 2] = m0, m1, a, b, c
        u, w = a + b, b + c
        S = u + w + R; v = x[t] - m0 - m1
        mf[t, 0], mf[t, 1] = m0 + u * v / S, m1 + w * v / S
        Pf[t, 0], Pf[t, 1], Pf[t, 2] = a - u * u / S, b - u * w / S, c - w * w / S
        ll -= 0.5 * (np.log(2 * np.pi * S) + v * v / S)
    return mp, Pp, mf, Pf, ll


@njit(cache=True)
def _mstep(x, gap, first, kappa, Q, S2, R, p0):
    """One EM step: RTS smoother (with lag-one covariances) -> expected sufficient statistics -> new (Q, S2, R). Also returns the
    log-likelihood at the INCOMING parameters."""
    mp, Pp, mf, Pf, ll = _filter(x, gap, first, kappa, Q, S2, R, p0)
    n = len(x); ms, Ps = mf.copy(), Pf.copy()
    sq = se = chi0 = sr = 0.0; ntr = nc = 0
    for t in range(n - 1, -1, -1):
        if t + 1 < n and not first[t + 1]:
            g = gap[t + 1]; phi = np.exp(-kappa * g)
            a, b, c = Pp[t + 1, 0], Pp[t + 1, 1], Pp[t + 1, 2]; det = a * c - b * b
            i00, i01, i11 = c / det, -b / det, a / det
            A00, A01, A10, A11 = Pf[t, 0], Pf[t, 1] * phi, Pf[t, 1], Pf[t, 2] * phi        # Pf F'
            J00, J01 = A00 * i00 + A01 * i01, A00 * i01 + A01 * i11
            J10, J11 = A10 * i00 + A11 * i01, A10 * i01 + A11 * i11
            d0, d1 = ms[t + 1, 0] - mp[t + 1, 0], ms[t + 1, 1] - mp[t + 1, 1]
            ms[t, 0] += J00 * d0 + J01 * d1; ms[t, 1] += J10 * d0 + J11 * d1
            e0, e1, e2 = Ps[t + 1, 0] - a, Ps[t + 1, 1] - b, Ps[t + 1, 2] - c
            M00, M01, M10, M11 = J00 * e0 + J01 * e1, J00 * e1 + J01 * e2, J10 * e0 + J11 * e1, J10 * e1 + J11 * e2
            Ps[t, 0] += M00 * J00 + M01 * J01; Ps[t, 1] += M00 * J10 + M01 * J11; Ps[t, 2] += M10 * J10 + M11 * J11
            C00 = Ps[t + 1, 0] * J00 + Ps[t + 1, 1] * J01                                    # cov(mu_{t+1}, mu_t | all)
            C11 = Ps[t + 1, 1] * J10 + Ps[t + 1, 2] * J11                                    # cov(chi_{t+1}, chi_t | all)
            dm = ms[t + 1, 0] - ms[t, 0]
            sq += (dm * dm + Ps[t + 1, 0] + Ps[t, 0] - 2 * C00) / g
            dc = ms[t + 1, 1] - phi * ms[t, 1]
            se += (dc * dc + Ps[t + 1, 2] + phi * phi * Ps[t, 2] - 2 * phi * C11) / (1 - phi * phi); ntr += 1
        if first[t]:
            chi0 += ms[t, 1] ** 2 + Ps[t, 2]; nc += 1
        r = x[t] - ms[t, 0] - ms[t, 1]
        sr += r * r + Ps[t, 0] + 2 * Ps[t, 1] + Ps[t, 2]
    return max(sq / ntr, 1e-8), max((se + chi0) / (ntr + nc), 1e-8), max(sr / n, 1e-8), ll


def em(x, gap, first, kappa, theta0, tol=1e-9, max_iter=20000, p0=P0):
    """EM from theta0 = (Q, S2, R). Returns the parameters, the filter at them (predicted and filtered moments), and diagnostics."""
    Q, S2, R = theta0; old, conv = -np.inf, False
    for it in range(1, max_iter + 1):
        Q, S2, R, ll = _mstep(x, gap, first, kappa, Q, S2, R, p0)
        if abs(ll - old) < tol * abs(ll):
            conv = True; break
        old = ll
    mp, Pp, mf, Pf, ll = _filter(x, gap, first, kappa, Q, S2, R, p0)
    return dict(Q=Q, S2=S2, R=R, ll=ll, iters=it, converged=conv, mp=mp, Pp=Pp, mf=mf, Pf=Pf)


def gain(mp, Pp, R, rows):
    """Weight the filter puts on a new observation's surprise when updating the CENTRE, at the given rows."""
    return (Pp[rows, 0] + Pp[rows, 1]) / (Pp[rows, 0] + 2 * Pp[rows, 1] + Pp[rows, 2] + R)
