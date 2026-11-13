"""EDA 2, on the same walk-forward spreads as eda.py (no MCMC needed):
 (a) the out-of-sample reversion slope against its no-reversion null: the same regression on random walks built from the
     year's own daily changes in shuffled order (a regression of future changes on the level is biased negative in short samples);
 (b) does formation OU-likeness predict profit WITHIN tiers B and C (tier A has w ~ 0 and would decide the quintiles alone)?
     Outcomes per pair-year in units of the formation sd, so stock pairs and ETF pairs are comparable;
 (c) idiosyncratic jumps (Engelberg, Gao & Jagannathan): when a deviation of 1.5 rolling sds opens, did one day's jump make it
     or a drift? How much comes back over the next 10 / 20 sessions in each case?
Output: out/slope_null.csv, out/quintiles_w_BC.csv, out/jumps.csv
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from universe import PAIRS

FORM, FWD = 504, 5
LP = np.log(pd.read_csv("data/close.csv", index_col=0, parse_dates=True))


def slope(st, sd):
    z, fwd = (st - st.mean()) / sd, (st[FWD:] - st[:-FWD]) / sd
    return np.polyfit(z[:-FWD], fwd, 1)[0]


def one(y, x, tier, Y, rng):
    s = LP[[y, x]].dropna()
    test = np.flatnonzero(s.index.year == Y)
    if len(test) < 120 or test[0] < FORM:
        return None, []
    i0, i1 = test[0], test[-1] + 1
    F = s.iloc[i0 - FORM:i0]
    beta = np.polyfit(F[x].values, F[y].values, 1)[0]
    sp = (s[y] - beta * s[x]).values[i0 - FORM:i1]
    sd, dsd = sp[:FORM].std(), np.diff(sp[:FORM]).std()
    st = sp[FORM:]
    d = np.diff(st)
    null = [slope(np.r_[st[0], st[0] + np.cumsum(rng.permutation(d))], sd) for _ in range(40)]
    row = dict(pair=f"{y}/{x}", tier=tier, year=Y, oos_slope5=slope(st, sd), null_slope5=np.mean(null), null_sd=np.std(null))
    # (c) events: |z| crosses 1.5 on a 60-session rolling window
    rm, rs = pd.Series(sp).rolling(60).mean().values, pd.Series(sp).rolling(60).std().values
    z = (sp - rm) / rs
    ev = []
    for t in range(FORM + 5, len(sp) - 20):
        if abs(z[t]) >= 1.5 > abs(z[t - 1]):
            moves = np.diff(sp[t - 5:t + 1])
            j = moves[np.argmax(np.abs(moves))]
            total = sp[t] - sp[t - 5]
            jump = abs(j) > 3 * dsd and np.sign(j) == np.sign(total) and abs(j) >= 0.5 * abs(total)
            back = lambda k: -np.sign(z[t]) * (sp[t + k] - sp[t]) / rs[t]
            ev.append(dict(pair=f"{y}/{x}", tier=tier, year=Y, date=s.index[i0 - FORM + t], jump=jump, back10=back(10), back20=back(20)))
    return row, ev


if __name__ == "__main__":
    jobs = [(y, x, t, Y) for y, x, t in PAIRS for Y in range(2006, 2027)]
    res = Parallel(n_jobs=8)(delayed(one)(*j, np.random.default_rng(i)) for i, j in enumerate(jobs))
    S = pd.DataFrame([r for r, _ in res if r is not None])
    S.to_csv("out/slope_null.csv", index=False)
    J = pd.DataFrame([e for _, ev in res for e in ev])
    J.to_csv("out/jumps.csv", index=False)
    pd.set_option("display.width", 250)
    S["excess"] = S.oos_slope5 - S.null_slope5
    t = S.groupby("pair", sort=False).agg(tier=("tier", "first"), slope=("oos_slope5", "mean"), null=("null_slope5", "mean"),
                                         excess=("excess", "mean"), excess_t=("excess", lambda v: v.mean() / v.std() * np.sqrt(len(v))))
    print("(a) OOS 5-session reversion slope vs its random-walk null\n", t.round(3).to_string())
    print("\nby tier:\n", t.groupby("tier")[["slope", "null", "excess"]].median().round(3).to_string(),
          "\npairs with excess t < -2:", (t.excess_t < -2).groupby(t.tier).sum().to_dict())
    P = pd.read_csv("out/pair_years.csv").merge(S[["pair", "year", "excess"]], on=["pair", "year"])
    BC = P[P.tier != "A"].copy()
    sd = lambda r: r.cost / r.cost_over_sd                                      # formation sd of the spread
    BC["z60_net_sd"], BC["bertram_net_sd"] = BC.z60_net / sd(BC), BC.bertram_net / sd(BC)
    BC["w_quintile"] = pd.qcut(BC.form_w, 5, labels=["Q1 lowest w", "Q2", "Q3", "Q4", "Q5 highest w"])
    Q = BC.groupby("w_quintile", observed=True).agg(w=("form_w", "median"), n=("pair", "size"), excess_slope=("excess", "mean"),
                                                    z60_net_sd=("z60_net_sd", "mean"), z60_positive=("z60_net", lambda v: (v > 0).mean()),
                                                    bertram_net_sd=("bertram_net_sd", "mean"), bertram_positive=("bertram_net", lambda v: (v > 0).mean()),
                                                    tier_C_share=("tier", lambda v: (v == "C").mean()))
    Q.to_csv("out/quintiles_w_BC.csv")
    print("\n(b) tiers B and C only, by formation w quintile (net P&L in formation sds per pair-year)\n", Q.round(3).to_string())
    for tier in ("B", "C"):
        g = BC[BC.tier == tier]
        print(f"   tier {tier}: Spearman(form_w, z60_net_sd) = {g.form_w.corr(g.z60_net_sd, method='spearman'):.3f}, "
              f"(form_w, excess slope) = {g.form_w.corr(g.excess, method='spearman'):.3f}, n = {len(g)}")
    G = J.groupby(["tier", "jump"]).agg(events=("back10", "size"), back10=("back10", "mean"), back10_se=("back10", lambda v: v.std() / np.sqrt(len(v))),
                                         back20=("back20", "mean"), back20_se=("back20", lambda v: v.std() / np.sqrt(len(v))))
    print("\n(c) recovery toward the centre after a 1.5-sd deviation opens (rolling sds; positive = comes back)\n", G.round(3).to_string())
