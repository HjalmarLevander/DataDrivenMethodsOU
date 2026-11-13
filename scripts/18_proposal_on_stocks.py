"""Stage 18: the PROPOSAL'S OWN POLICY SET, unchanged, on the asset class the posterior screen picked.

This is the proposal (ProjectProposal_DataDriven.pdf §3) applied to S&P 500 same-industry stock pairs instead of crack spreads.
Nothing about the method is altered -- the exploration is the asset, not the rule.

  window      trailing 252 observations, refit every 5 sessions (proposal: weekly)
  posterior   joint (kappa, s, mu) under the proposal's priors -- log h ~ U(log 1, log 2000), log(s/s_dev) ~ N(0, 1.5^2),
              mu ~ N(mu_dev, (5 s_dev)^2), with mu_dev and s_dev frozen from the development period (GridOU, exact up to its grid)
  band        Bertram's m*(theta, c), eq. (3): depends on s and c only
  policies    z = 2 (252-observation scale) | MLE plug-in | posterior-median plug-in | the full filter (eq. 4: U <= u0 and p >= p0)
  entry       |S_t - mu_hat| >= m*, direction q = -sign(S_t - mu_hat), fill next session
  exits       FROZEN at entry: profit at the opposite boundary m0_e, adverse stop at 4 s0_e, 20-session holding cap
  costs       fixed round-trip scenarios, as the proposal specifies; the break-even cost is reported
H2 is the question: does the uncertainty filter beat the plug-in after costs? H3: does any gain survive the trade-count control?
Development data only (2003-2012). Output: results/extension/tables/proposal_on_stocks.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/selective_pairs"))
import run_crsp

run_crsp.RAW = ROOT / "data/raw/equity"
from project import paths
from project.features import posterior_gate
from project.models import m_star, ou_mle
from project.online import GridOU
from project.simtrade import trade

WIN, REFIT, HOLD, STOP, NDRAW = 252, 5, 20, 4.0, 400
COSTS_BP = (0, 2, 5, 10, 20, 40)
GRID_P0, GRID_U0 = (0.80, 0.90, 0.95), (0.25, 0.50, 1.00)
HL = np.geomspace(1, 2000, 50)


def fits(s, start, end, c, mu_dev, s_dev, rng):
    """Per-day centre, band, scale and gate flags for each policy, from data up to each day only."""
    T = len(s)
    nan = np.full(T, np.nan)
    pol = {k: dict(mu=nan.copy(), h=nan.copy(), s=nan.copy()) for k in ("z = 2", "MLE plug-in", "posterior plug-in")}
    for p0 in GRID_P0:
        for u0 in GRID_U0:
            pol[f"filter {p0:.2f}/{u0:.2f}"] = dict(mu=nan.copy(), h=nan.copy(), s=nan.copy(),
                                                    gl=np.zeros(T, bool), gs=np.zeros(T, bool))
    sig = np.geomspace(0.02, 8.0, 50) * s_dev
    lp = lambda k, sg: -0.5 * (np.log(sg / np.sqrt(2 * k) / s_dev) / 1.5) ** 2
    for a in range(start, end, REFIT):
        w = s[a - WIN + 1:a + 1]
        if not np.isfinite(w).all():
            continue
        g = GridOU(1, HL, sig, lp, m0=mu_dev, tau=5 * s_dev)
        for i in range(len(w) - 1):
            g.add(w[i:i + 1], w[i + 1:i + 2])
        kd, sd_, md = g.draws(NDRAW, rng)[0]
        _, s_mle, mu_mle = ou_mle(w)
        b_mle, b_post = float(m_star(s_mle, c)), float(m_star(np.median(sd_), c))
        nxt = min(a + REFIT, end)
        sl = slice(a, nxt)
        pol["z = 2"]["mu"][sl], pol["z = 2"]["h"][sl], pol["z = 2"]["s"][sl] = w.mean(), 2 * w.std(), w.std()
        pol["MLE plug-in"]["mu"][sl], pol["MLE plug-in"]["h"][sl], pol["MLE plug-in"]["s"][sl] = mu_mle, b_mle, s_mle
        pol["posterior plug-in"]["mu"][sl] = np.median(md)
        pol["posterior plug-in"]["h"][sl], pol["posterior plug-in"]["s"][sl] = b_post, np.median(sd_)
        for p0 in GRID_P0:
            for u0 in GRID_U0:
                d = pol[f"filter {p0:.2f}/{u0:.2f}"]
                d["mu"][sl], d["h"][sl], d["s"][sl] = mu_mle, b_mle, s_mle      # the baseline candidate, as eq. (4) requires
                for t in range(a, nxt):
                    d["gl"][t] = posterior_gate(s[t], md, sd_, c, +1, p0, u0)
                    d["gs"][t] = posterior_gate(s[t], md, sd_, c, -1, p0, u0)
    return pol


def one(key, s, beta, start, mu_dev, s_dev, seed):
    rng = np.random.default_rng(seed)
    T = len(s)
    out = {"key": key}
    for bp in COSTS_BP:
        c = bp * 1e-4
        pol = fits(s, start, T, max(c, 1e-9), mu_dev, s_dev, rng)
        for name, d in pol.items():
            ok = np.isfinite(d["mu"]) & np.isfinite(d["h"])
            mu, h, sc = np.nan_to_num(d["mu"]), np.nan_to_num(d["h"], nan=1e9), np.nan_to_num(d["s"], nan=1.0)
            gl = d.get("gl", ok) & ok
            gs = d.get("gs", ok) & ok
            pnl, ent, ext, net = trade(s, mu, h, sc, gl, gs, c, start, cap=HOLD, stop_k=STOP, delay=1)
            out[f"{name}|{bp}"] = float(pnl[start:].sum() / (1 + beta))
            out[f"n|{name}|{bp}"] = len(net)
    return out


def main():
    R, P, Q, mem, gics = run_crsp.load()
    M = pd.read_csv(ROOT / "experiments/wide_stock_screen/out/pairs.csv")
    M = M.sample(n=1500, random_state=1)
    dates = R.index
    starts = [np.searchsorted(dates, pd.Timestamp(f"{y}-{m:02d}-01")) for y in range(2003, 2013) for m in (1, 7)]
    jobs = []
    for _, row in M.iterrows():
        f = starts[row.period]
        end = min(f + 126, len(dates))
        a, b = int(row.Y), int(row.X)
        seg = R[[a, b]].iloc[f - WIN:end]
        if seg.iloc[:WIN].isna().any().any():
            continue
        li = np.log((1 + seg).cumprod())
        s = (li[a] - row.beta * li[b]).ffill().values
        jobs.append((row.key, s, row.beta, WIN, s[:WIN].mean(), s[:WIN].std(), 7000 + len(jobs)))
    print(f"{len(jobs)} pair-periods x {len(COSTS_BP)} cost levels", flush=True)
    res = Parallel(n_jobs=8, verbose=1)(delayed(one)(*j) for j in jobs)
    D = pd.DataFrame(res)
    names = ["z = 2", "MLE plug-in", "posterior plug-in"] + [f"filter {p:.2f}/{u:.2f}" for p in GRID_P0 for u in GRID_U0]
    rows = []
    for name in names:
        for bp in COSTS_BP:
            v = D[f"{name}|{bp}"]
            n = D[f"n|{name}|{bp}"].sum()
            rows.append(dict(policy=name, cost_bp=bp, total=v.sum(), per_pair_period=v.mean(),
                             t=v.mean() / (v.std() / np.sqrt(len(v))), trades=int(n),
                             bp_per_trade=1e4 * v.sum() / n if n else np.nan))
    T2 = pd.DataFrame(rows)
    T2.round(4).to_csv(paths.EXT_T / "proposal_on_stocks.csv", index=False)
    pd.set_option("display.width", 220)
    print("\nnet P&L per pair-period (log-spread units per unit gross notional), by round-trip cost in bp\n")
    print(T2.pivot(index="policy", columns="cost_bp", values="per_pair_period").reindex(names).round(4).to_string())
    print("\nt-statistic\n", T2.pivot(index="policy", columns="cost_bp", values="t").reindex(names).round(2).to_string())
    print("\ntrades\n", T2.pivot(index="policy", columns="cost_bp", values="trades").reindex(names).to_string())


if __name__ == "__main__":
    main()
