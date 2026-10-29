"""Pull the equity-residual dataset from WRDS (wrds_equity.sql). Never runs on import: it needs your WRDS login and Duo approval.

    from ouspread.data.equity import pull
    pull("your_wrds_username")          # writes data/raw/equity/{sp500_members,sector_etfs,gics_history,daily,delistings}.parquet

Raw files are written once and never modified; everything derived (residuals, universes) is built from them by code.
"""
from __future__ import annotations

import re
from pathlib import Path

from .pull import RAW_DIR

SQL = Path(__file__).with_name("wrds_equity.sql")


def queries(start: str = "2000-01-01", end: str = "2024-12-31", sql: str | Path = SQL) -> dict[str, str]:
    """{name: SQL} parsed from the '-- name:' blocks, with the dates filled in. Inspect before running."""
    text = Path(__file__).with_name(sql).read_text() if isinstance(sql, str) else sql.read_text()
    blocks = re.split(r"^-- name: (\w+)\s*$", text, flags=re.M)[1:]
    # '%' is escaped as '%%': the driver treats a bare % (as in ILIKE '%SPDR%') as a parameter placeholder
    return {name: body.format(start=start, end=end).strip().replace("%", "%%") for name, body in zip(blocks[::2], blocks[1::2])}


def pull(username: str, start: str = "2000-01-01", end: str = "2024-12-31", out: Path | None = None, sql: str | Path = SQL) -> None:
    import wrds                                            # pip install wrds; prompts for password and Duo
    out = out or RAW_DIR / "equity"; out.mkdir(parents=True, exist_ok=True)
    db = wrds.Connection(wrds_username=username)
    try:
        for name, q in queries(start, end, sql).items():
            df = db.raw_sql(q)
            df.to_parquet(out / f"{name}.parquet", index=False)
            print(f"{name}: {len(df):,} rows")
    finally:
        db.close()


# ---- point-in-time panels from the raw pull ------------------------------------------------------------------------------------
# GICS sector -> SPDR sector ETF ticker. Real estate (60) used the financials ETF until XLRE launched; telecom / communication
# services (50) used the technology ETF until XLC launched (both are how the SPDR funds themselves held those stocks).
SECTOR_ETF = {"10": "XLE", "15": "XLB", "20": "XLI", "25": "XLY", "30": "XLP", "35": "XLV", "40": "XLF", "45": "XLK", "50": "XLC",
              "55": "XLU", "60": "XLRE"}
LATE = {"XLRE": ("2015-10-08", "XLF"), "XLC": ("2018-06-19", "XLK")}


def load(path: Path | None = None) -> dict:
    """Raw tables, lightly typed. Delisting returns are folded into the delisting day's return."""
    import pandas as pd
    p = path or RAW_DIR / "equity"; t = {n: pd.read_parquet(p / f"{n}.parquet") for n in ("sp500_members", "sector_etfs", "gics_history", "daily", "delistings")}
    d = t["daily"]; d["date"] = pd.to_datetime(d.date)
    num = ["prc", "ret", "retx", "vol", "shrout", "bid", "ask", "cfacpr"]; d[num] = d[num].astype(float)   # nullable -> plain floats
    t["delistings"]["dlret"] = t["delistings"].dlret.astype(float)
    x = t["delistings"].dropna(subset=["dlret"]); x = x[x.dlstcd != 100]
    x = x.assign(date=pd.to_datetime(x.dlstdt))[["permno", "date", "dlret"]]
    d = d.merge(x, on=["permno", "date"], how="left")
    total = (1 + d.ret.fillna(0)) * (1 + d.dlret.fillna(0)) - 1        # a missing regular return with a delisting return = the dlret
    d["ret"] = total.where(d.ret.notna() | d.dlret.notna())
    d["mid"] = d.prc.abs(); d["half_spread"] = ((d.ask - d.bid) / (d.ask + d.bid)).where((d.ask > d.bid) & (d.bid > 0))
    t["daily"] = d.drop(columns="dlret")
    return t


def panels(t: dict, start: str, end: str) -> dict:
    """Wide date x permno panels on [start, end]: returns, mid price, half-spread, membership mask, and each stock's ETF permno."""
    import numpy as np
    import pandas as pd
    d = t["daily"]; d = d[(d.date >= start) & (d.date <= end)]
    wide = lambda c: d.pivot(index="date", columns="permno", values=c)
    R, P, HS = wide("ret"), wide("mid"), wide("half_spread"); dates = R.index
    mem = pd.DataFrame(False, dates, R.columns)
    for r in t["sp500_members"].itertuples():
        if r.permno in mem.columns:
            mem.loc[(dates >= pd.Timestamp(r.member_from)) & (dates <= pd.Timestamp(r.member_to)), r.permno] = True
    etf = t["sector_etfs"].groupby("ticker").permno.first()
    sec = pd.DataFrame(np.nan, dates, R.columns)
    for r in t["gics_history"].itertuples():
        if r.permno not in sec.columns or pd.isna(r.gsector):
            continue
        a = max(pd.Timestamp(r.indfrom), pd.Timestamp(r.linkdt)); b = min(pd.Timestamp(r.indthru) if pd.notna(r.indthru) else dates[-1],
                                                                          pd.Timestamp(r.linkenddt) if pd.notna(r.linkenddt) else dates[-1])
        tick = SECTOR_ETF.get(str(r.gsector)[:2])
        if tick is None:
            continue
        on = (dates >= a) & (dates <= b)
        if tick in LATE:
            early = dates < pd.Timestamp(LATE[tick][0]); sec.loc[on & early, r.permno] = etf[LATE[tick][1]]; sec.loc[on & ~early, r.permno] = etf[tick]
        else:
            sec.loc[on, r.permno] = etf[tick]
    return {"R": R, "P": P, "HS": HS, "member": mem & sec.notna(), "etf": sec, "etf_ids": etf}
