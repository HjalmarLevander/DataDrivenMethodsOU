"""Extension: Bertram's bands with ESTIMATED parameters -- MCMC posterior vs plug-in rules.

A  simulated OU, several half-lives and costs (no data needed)
B  crack spreads, 2010-17 (needs data/processed/ from scripts 01-02)
C  futures butterflies, 2000-10 and 2011-17: the $1M MCMC and MLE books (needs futspread; settings: config `flies:`)
D  sensitivity, MCMC book on 2000-10 only: the vote (0.3-0.9) and the size per trade (2.5-20% of the book).
   Not in the default run: python scripts/04_extend.py D
P  the presentation: every number and figure, to results/extension/presentation/.  Up to 2017 by default; add oos
   for 2018-20, 2018-25 and 2021-25 (make oos): python scripts/04_extend.py P oos
Engine runs are saved in results/extension/runs/ and shared by C, D and P (project.futures.runs).
Output: results/extension/tables/, figures/ and presentation/.
Usage: python scripts/04_extend.py [A] [B] [C] [D] [P] [oos]  (default: A B C P)
"""
import sys

import pandas as pd

from project import extension as X
from project import paths
from project import plotting as P

T, F = paths.EXT_T, paths.EXT_F


def part_a():
    A = X.part_a()
    A.to_csv(T / "A_simulated.csv")
    P.extension_a(A, X.X["chat"], F / "A_simulated.png")
    print(A.to_string())


def part_b():
    out = X.part_b()
    if out is None:
        return print("part B skipped: no data/processed/pair_G.parquet (run scripts 01-02)")
    B, dg, dd = out
    B.to_csv(T / "B_crack_dev.csv", index=False)
    P.extension_b(dg, dd, F / "B_crack_equity.png")
    print(B.to_string(index=False))


def part_c():
    from project.futures import universe as U
    from project.futures.study import part_c as run
    books, S, D, W = run(paths.config()["flies"])
    for (p, m), b in books.items():
        b["T"].to_csv(T / f"C_trades_{p}_{m}.csv", index=False)
        b["L"].to_csv(T / f"C_daily_{p}_{m}.csv")
    for m in ("mcmc", "mle"):                                  # the shareable trade list: both periods, one file
        pd.concat([books[(p, m)]["list"] for p in ("train", "test")]).to_csv(T / f"C_trade_list_{m}.csv", index=False)
    S.round(4).to_csv(T / "C_books.csv", index=False)
    pd.concat({f"{p}_{m}": b["yearly"] for (p, m), b in books.items()}, names=["book"]).round(4).to_csv(T / "C_yearly.csv")
    D.round(3).to_csv(T / "C_mcmc_minus_mle.csv", index=False)
    W.round(3).to_csv(T / "C_who_traded.csv")
    P.extension_c({k: b["L"] for k, b in books.items()}, U.SPLIT, F / "C_equity.png")
    with pd.option_context("display.width", 200):
        print(S.round(3).to_string(index=False), D.round(2).to_string(index=False), W.round(2).to_string(), sep="\n\n")


VOTES = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
SIZES = (0.025, 0.0333, 0.05, 0.075, 0.1, 0.2)


def _train_mcmc(**setting):
    from project import evaluation as E
    from project.futures import runs
    b = runs.books(2000, 2010, ("mcmc",), **setting)["mcmc"]
    return {**setting, **E.book_summary(b["daily"], b["trades"], runs.returns(b["daily"]), b["calls"])}


def part_d():
    from project.futures import runs
    runs.ensure([(2000, 2010, ("mcmc",), j) for j in [{"vote": v} for v in VOTES] + [{"W": w} for w in SIZES]],
                njobs=10, note="part D: 2000-10 sensitivity")
    V = pd.DataFrame([_train_mcmc(vote=v) for v in VOTES])
    S = pd.DataFrame([_train_mcmc(W=w) for w in SIZES])
    V.round(4).to_csv(T / "D_vote.csv", index=False)
    S.round(4).to_csv(T / "D_size.csv", index=False)
    P.sensitivity(V, S, F / "D_sensitivity.png")
    print(V.round(3).to_string(index=False), S.round(3).to_string(index=False), sep="\n\n")


PRESENT = paths.RESULTS / "extension" / "presentation"
NOTE = {"2018-20": "the pre-registered test: run once on the frozen rule",
        "2018-25": "the frozen list, never updated, traded to 2025",
        "2021-25": "the 2018-25 run from 2021-01-01; final equity: $1M invested on that day"}
FROZEN = "frozen config: $1M, 10x max leverage, base cost, MCMC vote 0.5, MLE k = 1"


def part_p(oos=False):
    from project.futures import present as PR
    from project.futures import runs
    out = PRESENT
    out.mkdir(parents=True, exist_ok=True)
    runs.ensure(PR.jobs(oos), note="part P (presentation)")
    col = {"MCMC": P.COL["mcmc"], "MLE": P.COL["mle"]}
    S = PR.p1(oos)                                                         # P1 and P2: results by period
    S.round(6).to_csv(out / "P1_results_by_period.csv", index=False)
    for p, d in S.groupby("period", sort=False):
        title = f"{p}: {d.label.iloc[0]}"
        P.results_table({r.method: r._asdict() for r in d.itertuples()}, PR.ROWS, title, out / f"P1_table_{p}.png",
                        note="; ".join(filter(None, (NOTE.get(p), FROZEN))), colors=col)
        P.equity_dd(PR.p2(p), f"{p}, {d.label.iloc[0]}: $1M, 10x max leverage", out / f"P2_equity_{p}.png")
    V = PR.p3(oos)                                                         # P3: vote sweep
    V.round(4).to_csv(out / "P3_vote_sweep.csv", index=False)
    P.vote_sweep(V, out / "P3_vote_sweep.png")
    W = PR.p4(oos)                                                         # P4: shared vs one-book trades
    W.round(4).to_csv(out / "P4_trade_groups.csv", index=False)
    P.trade_groups(W, out / "P4_trade_groups.png")
    C = PR.p6a(oos)                                                        # P6a: costs
    C.round(4).to_csv(out / "P6a_costs.csv", index=False)
    P.cost_lines(C, out / "P6a_costs.png")
    T, dates, x = PR.p6d()                                                 # P6d: one fly-year
    T.to_csv(out / "P6d_example_fly.csv", index=False)
    P.example_fly(T, dates, x, T.fly.iloc[0], out / "P6d_example_fly.png")
    if oos:
        F = PR.p5()                                                        # P5: frozen vs annual (post hoc)
        F.round(6).to_csv(out / "P5_frozen_vs_annual.csv", index=False)
        P.reselect({k: b["daily"] for k, b in PR.annual_books().items()}, out / "P5_frozen_vs_annual.png",
                   "10x max leverage", "Annual re-selection is exploratory (added after seeing the frozen result)",
                   transparent=True)
        B = PR.p6b()                                                       # P6b: sectors, and without dairy
        B.round(6).to_csv(out / "P6b_sectors.csv", index=False)
        PR.p6b_without_dairy().round(6).to_csv(out / "P6b_without_dairy.csv", index=False)
        P.sectors(B, out / "P6b_sectors.png")
        L = PR.p6c()                                                       # P6c: leverage (post hoc)
        L.round(6).to_csv(out / "P6c_leverage.csv", index=False)
        P.results_table({f"{r.method} {r.lev}x": r._asdict() for r in L.itertuples()}, PR.ROWS,
                        "2018-25 at 10x, 20x and 40x max leverage (post hoc sizing illustration)",
                        out / "P6c_leverage.png", note="every position x lev / 10, rebalanced daily, so Sharpe is "
                        "unchanged; margin calls: days on which margin would exceed equity",
                        colors={f"{m} {v}x": c for m, c in col.items() for v in (10, 20, 40)})
    with pd.option_context("display.width", 250):
        print(S.set_index(["period", "method"])[PR.KEYS].round(3).to_string())
    print("outputs in", out.relative_to(paths.ROOT))


if __name__ == "__main__":
    paths.ensure()
    args = sys.argv[1:]
    parts = [a for a in args if a != "oos"] or ["A", "B", "C", "P"]
    for name, f in (("A", part_a), ("B", part_b), ("C", part_c), ("D", part_d)):
        if name in parts:
            f()
    if "P" in parts:
        part_p(oos="oos" in args)
