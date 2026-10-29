"""Risk-adjusted head-to-head of ou_basket2 cells: annualised Sharpe and Sortino of per-window net P&L (21-session windows, x sqrt(12)).
Usage: python ou_risk.py"""
import numpy as np
from joblib import Parallel, delayed

import ou_basket2 as ob
from ouspread.data.pull import REPO_ROOT


def ratios(x):
    x = np.asarray(x); dn = np.sqrt(np.mean(np.minimum(x, 0) ** 2)); a = np.sqrt(12)
    return a * x.mean() / x.std(ddof=1), (a * x.mean() / dn if dn > 0 else np.nan), a / np.sqrt(len(x))   # Sharpe, Sortino, approx SE of Sharpe


if __name__ == "__main__":
    cells = [("fut", g, d, k) for g in ob.FUT for d in ("frozen", "rolling") for k in ("mle", "mcmc")] + \
            [("stk", g, d, k) for g in ob.STK for d in ("rolling", "frozen") for k in ("mle", "mcmc")]
    res = Parallel(n_jobs=-1)(delayed(ob.run)(*c) for c in cells); L = []
    for c, rows in zip(cells, res):
        s = ob.summary(rows); m = s["match"]; line = f"{c[0]} {c[1]:10s} {c[2]:7s} {c[3]:4s} |"
        for key, lab in (("ou", "OU"), ("z2", "z2"), (m, f"matched {m}")):
            sh, so, se = ratios(s[key]["per"]); line += f" {lab}: Sharpe {sh:+.2f} Sortino {so:+.2f} vol/window {np.std(s[key]['per']):.2f} |"
        L.append(line + f" Sharpe SE ~{se:.2f}, {len(rows)} windows"); print(L[-1], flush=True)
    (REPO_ROOT / "results" / "20261025_sweep" / "ou_risk.txt").write_text("\n".join(L) + "\n")
