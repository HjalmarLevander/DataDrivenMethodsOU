"""Stage 4: the extension.  Bertram's bands with ESTIMATED parameters: the MCMC posterior against maximum likelihood.

A  simulated OU: every policy of the proposal on paths with known parameters (no data needed)
B  crack spreads, 2010-17: the proposal's first market (needs data/processed/ from scripts 01-02; skipped without)
C  futures butterflies: the MCMC and MLE books on train, validation and out of sample      slides 6, 8, 9, 11, 13, 16
D  how the settings were chosen: vote and size on 2000-10, execution settings on 2011-17     slide 7
E  execution costs: +0 to +3 ticks of slippage                                               slide 12
F  the two deepest out-of-sample drawdowns, by market                                        slide 10
G  the trades of 2001-17: win rate, exits, years, markets                                    slides 17-20
H  exploratory: a stop loss and equal-risk sizing (neither is in the frozen rule)            slide 15
Parts C-H need the course's futspread package (README, Setup).  The engine runs behind them are made once and saved in
results/extension/runs/ (about 2 hours the first time, an estimate; seconds after); settings: configs/config.yaml.
Usage: python scripts/04_extend.py [A] [B] [C] [D] [E] [F] [G] [H]   (default: all)
Output: results/extension/tables/ and figures/, named by part.
"""
import sys

import pandas as pd

from project import extension as X
from project import paths
from project import plotting as P

T, F = paths.EXT_T, paths.EXT_F
WIDE = {"display.width": 200, "display.max_columns": 30}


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


YEAR_COLS = [("trades", "trades", "{:.0f}"), ("return", "return", "{:.1%}"), ("sharpe", "Sharpe", "{:.2f}"),
             ("max_dd", "max DD", "{:.1%}"), ("hac_t", "HAC t", "{:.2f}"), ("win", "win rate", "{:.0%}"),
             ("avg_win_bp", "avg win, bp", "{:.1f}"), ("avg_loss_bp", "avg loss, bp", "{:.1f}"),
             ("breakeven_win", "break-even win", "{:.0%}")]
ONE_BOOK_COLS = [("trades", "Trades", "{:.0f}"), ("return", "Return", "{:.1%}"), ("sharpe", "Sharpe", "{:.2f}"),
                 ("sortino", "Sortino", "{:.2f}"), ("max_dd", "Max DD", "{:.1%}"), ("calmar", "Calmar", "{:.2f}"),
                 ("t", "t", "{:.2f}"), ("hac_t", "HAC t", "{:.2f}"), ("win", "Win", "{:.0%}")]
TITLE = {"train": "Train", "validation": "Validation", "oos": "Out of sample"}
NOTE = ("trades counted in the year they close; win/loss in bp of the trade's notional; break-even win = |loss| / "
        "(win + |loss|); $1M, 40x max leverage (the 10x book x4); MCMC vote 0.5; MLE: the same model fitted by "
        "maximum likelihood, k = 1")


def part_c():
    from project.futures import deck as D
    from project.futures import runs
    runs.ensure(D.jobs())
    R, diff = D.results(), D.differences()
    R.round(6).to_csv(T / "C_results.csv", index=False)
    diff.round(4).to_csv(T / "C_differences.csv", index=False)
    for period in ("train", "validation", "oos"):
        years = D.PERIODS[period]
        name = f"{TITLE[period]} {years[0]}-{str(years[1])[2:]}"
        Y = {m: D.by_year(years, m) for m in D.BOOKS}
        pd.concat(Y, names=["book"]).round(6).to_csv(T / f"C_by_year_{period}.csv")
        P.equity_dd(D.equity(years), f"{name}: $1M, {D.LEV}x max leverage", F / f"C_equity_{period}.png")
        P.year_table({m: Y[m] for m in ("mcmc", "mle")}, YEAR_COLS,
                     f"{name} by year: MCMC vs MLE, $1M, {D.LEV}x max leverage", F / f"C_by_year_{period}.png", NOTE)
    P.year_table({"mcmc": D.by_year(D.PERIODS["oos"], "mcmc")}, ONE_BOOK_COLS, "MCMC by year, 2018-2025",
                 F / "C_by_year_oos_mcmc.png", "Trades counted in the year they close")
    with pd.option_context(*[x for kv in WIDE.items() for x in kv]):
        print(R.round(3).to_string(index=False), diff.round(2).to_string(index=False), sep="\n\n")


def part_d():
    """How the settings were chosen: the vote and the size per trade on 2000-10, the execution settings on 2011-17.
    Prints each table and the value with the highest Sharpe; the size is a return / drawdown trade-off, not a maximum."""
    from project.futures import deck as D
    from project.futures import runs
    runs.ensure([j for j in D.jobs() if j[3].keys() & {"vote", "W", "keep", "delta", "cap"}], njobs=10)
    V, S = D.sweeps()
    X = D.execution()
    V.round(4).to_csv(T / "D_vote.csv", index=False)
    S.round(4).to_csv(T / "D_size.csv", index=False)
    X.round(4).to_csv(T / "D_execution.csv", index=False)
    P.sensitivity(V, S, F / "D_sensitivity.png")
    cols = ["trades", "sharpe", "ret_yr", "max_dd", "hac_t", "bp_trade"]
    print("vote, 2000-10:", V[["vote", *cols]].round(3).to_string(index=False), sep="\n")
    print(f"  highest Sharpe: vote {D.best(V, None).vote.item():g} (the rule uses {D.config()['flies']['rule']['vote']:g})")
    print("\nsize per trade, 2000-10:", S[["W", *cols]].round(3).to_string(index=False), sep="\n")
    print("  no single best size: a larger size earns more, with a lower Sharpe and a deeper drawdown (the rule: 5%)")
    print("\nexecution, 2011-17:", X[["setting", "value", "ours", *cols]].round(3).to_string(index=False), sep="\n")
    for k, r in D.best(X, "setting").set_index("setting").iterrows():
        print(f"  highest Sharpe, {k}: {r.value} (the rule uses {X[(X.setting == k) & X.ours].value.item()})")


def part_e():
    from project.futures import deck as D
    from project.futures import runs
    runs.ensure([j for j in D.jobs() if "slip" in j[3]])
    C = D.costs()
    C.round(6).to_csv(T / "E_costs.csv", index=False)
    P.cost_lines(C, F / "E_costs.png")
    print(C.round(3).to_string(index=False))


def part_f():
    from project.futures import deck as D
    Dd = D.drawdowns()
    Dd.round(4).to_csv(T / "F_drawdowns.csv", index=False)
    for n, g in Dd.groupby("drawdown"):
        rows = [[r.market, r.sector, f"{'+' if r.pnl > 0 else '−'}${abs(r.pnl) / 1e3:,.1f}k", f"{r.share:.0%}"]
                for r in g.itertuples()]
        r = g.iloc[0]
        P.table(["Market", "Sector", "P&L", "Share of loss"], rows,
                f"Drawdown {n}: {r.start:%-d %b %Y} – {r.trough:%-d %b %Y}, {r.depth:.1%} of equity",
                F / f"F_drawdown_{n}.png", "MCMC book, 2018-25, 40x, frozen rule; P&L from the window's highest close "
                "to its low; depth from the book's high", widths=[2.6, 1.3, 1.2, 1.4])
    print(Dd.round(3).to_string(index=False))


def part_g():
    from project.futures import deck as D
    Tr = D.trades()
    for m, t in Tr.items():
        t.to_csv(T / f"G_trade_list_{m}.csv", index=False)
    books, exits, year, val, market = D.appendix(Tr)
    for name, df in (("books", books), ("exits_mcmc", exits), ("by_exit_year", year), ("validation", val),
                     ("by_market", market)):
        df.round(4).to_csv(T / f"G_{name}.csv", index=name in ("by_exit_year", "by_market"))
    b = books.set_index("book")
    P.bars(b[["win_rate"]].T.mul(100).rename(index={"win_rate": "winning trades"}), "Winning trades, %", "%",
           F / "G_win_rate.png")
    P.bars(b[["avg_win_bp", "avg_loss_bp", "avg_bp"]].T.rename(index={"avg_win_bp": "win", "avg_loss_bp": "loss",
           "avg_bp": "all trades"}), "Average trade return, net bp", "bp", F / "G_trade_bp.png")
    e = exits.set_index("exit_reason")
    P.bars(e[["usd_per_trade"]], "MCMC: average net P&L per trade by exit", "$", F / "G_exits_pnl.png",
           "{:,.0f}", [P.COL["mcmc"]])
    P.bars(e[["sessions_held"]], "MCMC: average holding time by exit", "sessions", F / "G_exits_hold.png",
           colors=[P.COL["mcmc"]])
    P.bars(year / 1e3, "Closed-trade net P&L by exit year, $ thousands", "$ thousands", F / "G_by_exit_year.png", "{:,.0f}")
    P.bars(market / 1e3, "Closed-trade net P&L by market, $ thousands", "$ thousands", F / "G_by_market.png", "{:,.0f}")
    with pd.option_context(*[x for kv in WIDE.items() for x in kv]):
        print(books.round(3).to_string(index=False), exits.round(1).to_string(index=False), val.round(2).to_string(
            index=False), market.round(0).to_string(), sep="\n\n")


def part_h():
    from project.futures import deck as D
    from project.futures import runs
    runs.ensure([j for j in D.jobs() if j[3].keys() & {"stop", "size"} or j[:2] == D.SIZING])
    E, Y = D.exploratory()
    E.round(6).to_csv(T / "H_exploratory.csv", index=False)
    Y.round(6).to_csv(T / "H_sizing_by_year.csv")
    P.year_table({"mcmc": Y}, ONE_BOOK_COLS, f"Equal-risk sizing, MCMC, {D.SIZING[0]}-{D.SIZING[1]}",
                 F / "H_sizing_by_year.png", "Trades counted in the year they close; exploratory, not the frozen rule")
    print(E.round(3).to_string(index=False))


PARTS = {"A": part_a, "B": part_b, "C": part_c, "D": part_d, "E": part_e, "F": part_f, "G": part_g, "H": part_h}

if __name__ == "__main__":
    paths.ensure()
    for name in sys.argv[1:] or PARTS:
        print(f"\n===== part {name} =====")
        PARTS[name]()
