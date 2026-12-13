"""Extension: Bertram's bands with ESTIMATED parameters -- MCMC posterior vs plug-in rules.

A  simulated OU, several half-lives and costs (no data needed)
B  crack spreads, 2010-17 (needs data/processed/ from scripts 01-02)
C  futures butterflies, 2000-10 and 2011-17: the $1M MCMC and MLE books (needs futspread; settings: config `flies:`)
Output: results/extension/tables/ and figures/.  Usage: python scripts/04_extend.py [A] [B] [C]  (default: all)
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
    S.round(4).to_csv(T / "C_books.csv", index=False)
    D.round(3).to_csv(T / "C_mcmc_minus_mle.csv", index=False)
    W.round(3).to_csv(T / "C_who_traded.csv")
    P.extension_c({k: b["L"] for k, b in books.items()}, U.SPLIT, F / "C_equity.png")
    with pd.option_context("display.width", 200):
        print(S.round(3).to_string(index=False), D.round(2).to_string(index=False), W.round(2).to_string(), sep="\n\n")


if __name__ == "__main__":
    paths.ensure()
    parts = sys.argv[1:] or ["A", "B", "C"]
    for name, f in (("A", part_a), ("B", part_b), ("C", part_c)):
        if name in parts:
            f()
