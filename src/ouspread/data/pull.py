"""Contract-level data for the proposal's two spreads (Section 2).

Source: the WRDS/Refinitiv Datastream futures tables (tr_ds_fut.wrds_fut_contract, wrds_contract_info), cached under
data/raw/ as contracts.parquet (one row per contract, keyed by futcode) and prices/<contrcode>.parquet (daily settlements).
Set OUSPREAD_RAW to read the cache from elsewhere. Raw files are never modified; everything here is derived from them.

ONE RULE: never difference across contracts. A continuous or stitched series jumps at every roll, and a backtest will
happily monetise those jumps (experiments/hjalmar/chart_vs_tradable.py: most of the gasoline crack's visible reversion is
roll jumps). Every series below is one delivery month M, held fixed.

    S^G_{t,M} = 42 F^RB_{t,M} - F^CL_{t,M},   S^D_{t,M} = 42 F^HO_{t,M} - F^CL_{t,M}      (USD/bbl, proposal eq. 1)

pair_panel(kind) -> one row per (M, date) where both legs settle, with
    level      the spread
    deadline   earliest last-trade / first-notice date over both legs
    left       trading sessions from date to deadline (sessions = dates on which any CL contract settles)
    gap        sessions since this pair's previous joint settlement (Delta in eq. 2; 1 almost always)
    obs        joint settlements of this pair strictly before date (eligibility needs 252)
    vol_ok     both legs traded in the previous session
    stale      a leg's settlement unchanged with zero volume (flagged, not removed)
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = ["RAW_DIR", "CODES", "load_contracts", "pair_panel", "calendar", "eligible", "eligible_table", "prior_constants"]

REPO_ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = Path(os.environ.get("OUSPREAD_RAW", REPO_ROOT / "data" / "raw"))
CODES = {"CL": 1986, "RB": 2091, "HO": 2029}
UNITS = {"CL": (-60.0, 200.0), "RB": (0.2, 6.0), "HO": (0.2, 6.0)}   # USD/bbl and USD/gal; CL went negative in Apr 2020
LEGS = {"G": "RB", "D": "HO"}


@lru_cache(maxsize=None)
def load_contracts(sym: str) -> pd.DataFrame:
    """Daily settlements of every contract of `sym`, with its delivery month and deadline. Checks units and deadlines."""
    c = pd.read_parquet(RAW_DIR / "contracts.parquet")
    c = c[c.contrcode == CODES[sym]].dropna(subset=["contract_year", "contract_month"])
    both = c.firstnoticedate.notna()
    if (c.firstnoticedate[both] < c.ltd[both]).any():           # NYMEX energy: first notice comes after last trade
        raise ValueError(f"{sym}: a first-notice date precedes last trade; the deadline rule needs revisiting")
    c["M"] = pd.PeriodIndex.from_fields(year=c.contract_year.astype(int), month=c.contract_month.astype(int), freq="M")
    c["deadline"] = c[["ltd", "firstnoticedate"]].min(axis=1)  # = ltd, by the check above, also where FND is missing
    p = pd.read_parquet(RAW_DIR / "prices" / f"{CODES[sym]}.parquet")
    d = (p.merge(c[["futcode", "M", "deadline"]], on="futcode").dropna(subset=["settlement"])
          .drop_duplicates(["futcode", "date"]).sort_values(["M", "date"]))
    d["settle"], d["volume"] = d.settlement.astype(float), d.volume.astype(float).fillna(0.0)
    lo, hi = UNITS[sym]
    med = d.groupby([d.M, d.date.dt.year]).settle.median()
    if not med.between(lo, hi).all():
        raise ValueError(f"{sym}: settlement units out of range for {list(med[~med.between(lo, hi)].index[:3])}")
    g = d.groupby("M")
    d["vol_prev"], d["stale"] = g.volume.shift(1), (g.settle.diff() == 0) & (d.volume == 0)
    return d[["M", "futcode", "date", "settle", "volume", "vol_prev", "stale", "deadline"]].reset_index(drop=True)


@lru_cache(maxsize=None)
def calendar() -> pd.DatetimeIndex:
    """Trading sessions: every date on which some CL contract settles."""
    return pd.DatetimeIndex(np.sort(load_contracts("CL").date.unique()))


@lru_cache(maxsize=None)
def pair_panel(kind: str) -> pd.DataFrame:
    """Fixed-pair spread panel for kind 'G' (gasoline crack) or 'D' (distillate crack). See module docstring."""
    prod, cl = load_contracts(LEGS[kind]), load_contracts("CL")
    d = prod.merge(cl, on=["M", "date"], suffixes=("_p", "_c"))
    d["level"] = 42.0 * d.settle_p - d.settle_c
    d["deadline"] = d[["deadline_p", "deadline_c"]].min(axis=1)
    d = d[d.date <= d.deadline].sort_values(["M", "date"]).reset_index(drop=True)
    cal = calendar(); pos = cal.get_indexer(d.date)
    d["left"] = cal.get_indexer(d.deadline, method="pad") - pos
    d["gap"] = d.groupby("M")["date"].transform(lambda s: pd.Series(cal.get_indexer(s), s.index).diff()).fillna(1).astype(int)
    d["obs"] = d.groupby("M").cumcount()
    d["vol_ok"] = (d.vol_prev_p > 0) & (d.vol_prev_c > 0)
    d["stale"] = d.stale_p | d.stale_c
    return d[["M", "date", "level", "deadline", "left", "gap", "obs", "vol_ok", "stale"]]


def eligible(panel: pd.DataFrame, date, need_left: int, need_obs: int = 252):
    """When flat: the nearest delivery month on `date` with previous-session volume in both legs, `need_obs` prior joint
    settlements, and at least `need_left` sessions before its deadline. None if no pair qualifies."""
    e = panel[(panel.date == date) & panel.vol_ok & (panel.obs >= need_obs) & (panel.left >= need_left)]
    return None if e.empty else e.loc[e.deadline.idxmin(), "M"]


@lru_cache(maxsize=None)
def eligible_table(kind: str, need_left: int, need_obs: int = 252) -> pd.Series:
    """eligible() for every date at once: date -> nearest qualifying delivery month."""
    p = pair_panel(kind)
    e = p[p.vol_ok & (p.obs >= need_obs) & (p.left >= need_left)]
    return e.loc[e.groupby("date").deadline.idxmin()].set_index("date").M


@lru_cache(maxsize=None)
def prior_constants(kind: str, need_left: int = 26, window: int = 252) -> tuple[float, float]:
    """(mu_dev, s_dev): medians, over 2010-2017 dates, of the eligible fixed pair's trailing-window mean and sd.
    The proposal freezes these per spread type before any validation or test data are used."""
    p = pair_panel(kind)
    g = p.groupby("M")["level"]
    p = p.assign(wm=g.transform(lambda s: s.rolling(window).mean()), ws=g.transform(lambda s: s.rolling(window).std(ddof=0)))
    el = eligible_table(kind, need_left)
    el = el[(el.index >= "2010-01-01") & (el.index <= "2017-12-31")]
    rows = p.set_index(["date", "M"]).loc[list(zip(el.index, el.values)), ["wm", "ws"]]
    return float(rows.wm.median()), float(rows.ws.median())
