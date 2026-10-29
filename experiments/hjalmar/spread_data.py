"""Contract-level futures spreads from the Datastream pull in ~/futspread_data (the proposal's source).

spread(name) -> (P, B, V): date x delivery-month panels (columns are pandas Periods, the month of the first leg) holding
the spread level, business days left to the EARLIEST leg's last trade date, and whether every leg traded the day before.
held(B, V, buffer) -> per date, the nearest delivery month with >= buffer business days left: the contract a trader holds.

The spread list is the one fixed in src/ouspread/data/pull.py before any testing; it is not chosen on results.
Every change used downstream is WITHIN one delivery month: never difference across contracts.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path.home() / "futspread_data" / "raw"
CODES = {"CL": 1986, "RB": 2091, "HO": 2029, "BRN": 1575, "ZS": 3376, "ZM": 3256, "ZL": 456}
SPREADS = {                                                   # (symbol, weight, delivery-month offset)
    "gasoline crack": [("RB", 42.0, 0), ("CL", -1.0, 0)],                      # $/bbl
    "distillate crack": [("HO", 42.0, 0), ("CL", -1.0, 0)],                    # $/bbl
    "3-2-1 crack": [("RB", 28.0, 0), ("HO", 14.0, 0), ("CL", -1.0, 0)],        # (2*42 RB + 42 HO - 3 CL)/3, $/bbl
    "Brent-WTI": [("BRN", 1.0, 0), ("CL", -1.0, 0)],                           # $/bbl
    "soybean crush": [("ZM", 0.022, 0), ("ZL", 0.11, 0), ("ZS", -0.01, 0)],    # $/bu: meal $/ton, oil c/lb, beans c/bu
    "CL calendar": [("CL", 1.0, 0), ("CL", -1.0, 1)],                          # month M minus month M+1, $/bbl
}


@lru_cache(maxsize=None)
def _leg(sym):
    c = pd.read_parquet(RAW / "contracts.parquet")
    c = c[c.contrcode == CODES[sym]].dropna(subset=["contract_year", "contract_month"])
    c["M"] = pd.PeriodIndex.from_fields(year=c.contract_year.astype(int), month=c.contract_month.astype(int), freq="M")
    p = pd.read_parquet(RAW / "prices" / f"{CODES[sym]}.parquet")
    d = p.merge(c[["futcode", "M", "ltd"]], on="futcode").dropna(subset=["settlement"]).sort_values(["M", "date"])
    d["settlement"], d["volume"] = d.settlement.astype(float), d.volume.astype(float)       # nullable Float64 -> float
    d["vol_lag"] = d.groupby("M")["volume"].shift(1)
    return d[["M", "date", "settlement", "vol_lag", "ltd"]]


@lru_cache(maxsize=None)
def spread(name):
    legs, d = SPREADS[name], None
    for i, (sym, _, k) in enumerate(legs):
        g = _leg(sym).copy(); g["M"] = g.M - k                     # contract M+k is filed under key M
        g = g.rename(columns={"settlement": f"p{i}", "vol_lag": f"v{i}", "ltd": f"l{i}"})
        d = g if d is None else d.merge(g, on=["M", "date"])
    d["level"] = sum(w * d[f"p{i}"] for i, (_, w, _) in enumerate(legs))
    d["ltd"] = d[[f"l{i}" for i in range(len(legs))]].min(axis=1)
    d = d[d.date <= d.ltd].copy()
    d["bdays"] = np.busday_count(d.date.values.astype("datetime64[D]"), d.ltd.values.astype("datetime64[D]"))
    d["ok"] = (d[[f"v{i}" for i in range(len(legs))]] > 0).all(axis=1)
    piv = lambda v: d.pivot(index="date", columns="M", values=v).sort_index(axis=1)
    return piv("level"), piv("bdays"), piv("ok").fillna(False).astype(bool)


def held(B, V, buffer=30):
    E = (B >= buffer) & V
    has = E.values.any(axis=1)
    return pd.Series(B.columns[E.values.argmax(axis=1)], B.index)[has]
