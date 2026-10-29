"""Fixed-contract crack spreads from WRDS Datastream futures (proposal section 2).

S_G = 42 RB - CL and S_D = 42 HO - CL in USD/bbl, for one delivery month held fixed.
Never difference across contracts: a stitched series books roll jumps as profit.
"""
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from .paths import PROCESSED, RAW

LEGS = {"G": "RB", "D": "HO"}
SQL_CONTRACTS = "SELECT * FROM tr_ds_fut.wrds_contract_info WHERE contrcode IN ({codes})"
SQL_PRICES = ("SELECT futcode, date_ AS date, settlement, volume FROM tr_ds_fut.wrds_fut_contract "
              "WHERE futcode IN (SELECT futcode FROM tr_ds_fut.wrds_contract_info WHERE contrcode = {code})")


def get(cfg):
    """Fill data/raw once: from the local cache if it exists, else from WRDS. Raw files are never edited."""
    codes = cfg["data"]["codes"]
    cache = Path(cfg["data"]["local_cache"]).expanduser()
    if (RAW / "contracts.parquet").exists():
        return
    (RAW / "prices").mkdir(parents=True, exist_ok=True)
    if cache.exists():
        shutil.copy(cache / "contracts.parquet", RAW / "contracts.parquet")
        for code in codes.values():
            shutil.copy(cache / "prices" / f"{code}.parquet", RAW / "prices" / f"{code}.parquet")
        return
    import wrds  # needs a WRDS login
    db = wrds.Connection(wrds_username=cfg["data"]["wrds_user"])
    db.raw_sql(SQL_CONTRACTS.format(codes=",".join(map(str, codes.values())))).to_parquet(
        RAW / "contracts.parquet")
    for code in codes.values():
        db.raw_sql(SQL_PRICES.format(code=code)).to_parquet(RAW / "prices" / f"{code}.parquet")
    db.close()


def load_leg(sym, codes, gap_until="2017-12-31"):
    """Daily settlements of every contract of one product, with its trading deadline.

    Deadline = first-notice date. Where the vendor gives none, last trade minus the product's median
    gap between the two, learned from development-period contracts only (no later information).
    """
    c = pd.read_parquet(RAW / "contracts.parquet")
    c = c[c.contrcode == codes[sym]].dropna(subset=["contract_year", "contract_month", "lasttrddate"])
    early = c[c.lasttrddate <= gap_until]
    gap = (early.lasttrddate - early.firstnoticedate).dt.days.median()
    first_notice = c.firstnoticedate.fillna(c.lasttrddate - pd.Timedelta(days=gap) if gap > 3
                                            else c.lasttrddate)
    c["deadline"] = np.minimum(c.lasttrddate, first_notice)
    c["M"] = pd.PeriodIndex.from_fields(year=c.contract_year.astype(int),
                                        month=c.contract_month.astype(int), freq="M")
    p = pd.read_parquet(RAW / "prices" / f"{codes[sym]}.parquet")
    p = p.dropna(subset=["settlement"]).drop_duplicates(["futcode", "date"])
    d = p.merge(c[["futcode", "M", "deadline"]], on="futcode").sort_values(["M", "date"])
    d["settle"] = d.settlement.astype(float)
    d["vol_prev"] = d.groupby("M").volume.shift(1).astype(float)  # yesterday's volume
    return d[["M", "date", "settle", "vol_prev", "deadline"]]


def build(cfg):
    """data/processed/pair_{G,D}.parquet: one row per (delivery month, date)."""
    codes = cfg["data"]["codes"]
    crude = load_leg("CL", codes)
    sessions = pd.DatetimeIndex(np.sort(crude.date.unique()))
    for kind, sym in LEGS.items():
        d = load_leg(sym, codes).merge(crude, on=["M", "date"], suffixes=("_p", "_c"))
        d["level"] = 42.0 * d.settle_p - d.settle_c
        d["deadline"] = np.minimum(d.deadline_p, d.deadline_c)
        d = d[d.date <= d.deadline].sort_values(["M", "date"]).reset_index(drop=True)
        d["left"] = sessions.get_indexer(d.deadline, method="pad") - sessions.get_indexer(d.date)
        d["obs"] = d.groupby("M").cumcount()                  # prior joint settlements
        d["vol_ok"] = (d.vol_prev_p > 0) & (d.vol_prev_c > 0)
        d["M"] = d.M.astype(str)
        d[["M", "date", "level", "left", "obs", "vol_ok"]].to_parquet(PROCESSED / f"pair_{kind}.parquet")


def held_contracts(panel, need_left, need_obs=252):
    """date -> nearest delivery month that is tradable that day (volume yesterday, history, life)."""
    e = panel[panel.vol_ok & (panel.obs >= need_obs) & (panel.left >= need_left)]
    return e.loc[e.groupby("date").left.idxmin()].set_index("date").M
