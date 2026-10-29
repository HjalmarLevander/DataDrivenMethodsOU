"""Where does the crack-spread mean reversion people see on a chart come from?  Development years 2010-2017 only.

The front-month chart S_t is the level of whichever contract is front (here: the held contract, nearest with >= 30 business
days left). Its daily change splits exactly into
    dS_t = d_t (change inside yesterday's contract: what a holder earns) + j_t (jump to the next contract on a roll day: not earnable)
Signal: X = (S_t - trailing 252d mean of the chart) / trailing sd, i.e. "the chart looks stretched".
Slopes of the next-h-day change on X (fill at t+1), for the chart itself, its tradable part and its roll part:
    chart = tradable + roll, so the slopes add up.
Null: the tradable increments sign-flipped (one coin per date), roll jumps kept: is the tradable part predictable at all?
Also: the average level of each calendar delivery month, which shows how much of the chart's swing is seasonal pricing.
"""
import numpy as np
import pandas as pd
from reversion import Setup
from spread_data import spread

W, HZ, NSUR = 252, (5, 20, 60), 300
rng = np.random.default_rng(5)


def series(st):
    A, hr, hc = st.A0, st.hr, st.hc
    d = np.r_[0, A[hr[1:], hc[:-1]] - A[hr[:-1], hc[:-1]]]                 # inside yesterday's contract
    j = np.r_[0, A[hr[1:], hc[1:]] - A[hr[1:], hc[:-1]]]                   # contract switch (0 on non-roll days)
    ok = np.isfinite(d) & np.isfinite(j)
    return np.where(ok, d, 0), np.where(ok, j, 0), A[hr[0], hc[0]]


def slopes(d, j, s0, dates):
    S = s0 + np.cumsum(d + j); c1, c2 = np.r_[0, np.cumsum(S)], np.r_[0, np.cumsum(S * S)]
    k = np.flatnonzero((dates >= pd.Timestamp("2010-01-01")) & (dates <= pd.Timestamp("2017-12-31")))
    k = k[(k >= W) & (k + 1 + max(HZ) < len(S))]
    mu = (c1[k] - c1[k - W]) / W; sd = np.sqrt((c2[k] - c2[k - W]) / W - mu ** 2); X = (S[k] - mu) / sd
    cd, cj, out = np.r_[0, np.cumsum(d)], np.r_[0, np.cumsum(j)], {}
    for h in HZ:
        a, b = k + 2, k + 2 + h                                             # changes on days t+2 .. t+1+h
        for nm, c in (("tradable", cd), ("roll", cj)):
            Y = (c[b] - c[a]) / sd; x = X - X.mean(); out[nm, h] = x @ (Y - Y.mean()) / (x @ x)
        out["chart", h] = out["tradable", h] + out["roll", h]
    return out


for name in ("gasoline crack", "distillate crack"):
    st = Setup(name); d, j, s0 = series(st)
    P = spread(name)[0]; dates = P.index[st.hr]
    obs = slopes(d, j, s0, dates)
    nul = [slopes(rng.choice([-1.0, 1.0], len(d)) * d, j, s0, dates) for _ in range(NSUR)]
    print(f"\n{name}: slope of the next-h-day change on how stretched the FRONT-MONTH CHART looks (units of its 252d sd)")
    print(f"{'h':>3} | {'chart':>7} {'= tradable':>11} {'+ roll':>7} | tradable z vs null | chart z vs null")
    for h in HZ:
        nt = np.array([x["tradable", h] for x in nul]); nc = np.array([x["chart", h] for x in nul])
        print(f"{h:3d} | {obs['chart', h]:+7.3f} {obs['tradable', h]:+11.3f} {obs['roll', h]:+7.3f} | {(obs['tradable', h] - nt.mean()) / nt.std():+18.2f} | {(obs['chart', h] - nc.mean()) / nc.std():+15.2f}")
    # how much of the chart is seasonal: mean level of each delivery month, held contract, 2010-2017
    lv = pd.Series(P.values[st.hr, st.hc], dates); mth = pd.Series([P.columns[c].month for c in st.hc], dates)
    m = lv["2010":"2017"].groupby(mth["2010":"2017"]).mean()
    print("mean held level by delivery month ($/bbl): " + " ".join(f"{i}:{v:.1f}" for i, v in m.items()),
          f"| roll jumps per year {np.sum(j[(dates.year >= 2010) & (dates.year <= 2017)] != 0) / 8:.1f}, mean |jump| {np.abs(j[j != 0]).mean():.2f} $/bbl")
