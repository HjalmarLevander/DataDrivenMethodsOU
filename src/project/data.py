"""Immutable raw inputs and audited, fixed-delivery-month crack spreads."""

from functools import lru_cache
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from . import paths

CODES = {"CL": 1986, "RB": 2091, "HO": 2029}
LEGS = {"G": "RB", "D": "HO"}
RAW = paths.RAW
PROCESSED = paths.PROCESSED


def raw_files(raw=None):
    root = Path(raw or RAW)
    return [root / "contracts.parquet"] + [
        root / "prices" / f"{code}.parquet" for code in CODES.values()
    ]


def input_identity(raw=None):
    root = Path(raw or RAW)
    files = raw_files(root) + [root / "contract_changes.parquet", root / "specifications.csv"]
    return {str(p.relative_to(root)): paths.file_hash(p) for p in files if p.is_file()}


def get(cfg):
    """Copy an existing cache, or pull from WRDS only with an explicitly configured login."""
    paths.ensure()
    required = raw_files()
    if all(p.exists() for p in required):
        return input_identity()
    if any(p.exists() for p in required):
        raise FileExistsError(
            "Partial raw cache: restore missing inputs before retrying; existing raw files are never overwritten"
        )
    cache = Path(cfg["data"]["local_cache"]).expanduser()
    if all(p.exists() for p in raw_files(cache)):
        for p in raw_files(cache) + [
            cache / "contract_changes.parquet",
            cache / "specifications.csv",
        ]:
            if p.exists():
                target = RAW / p.relative_to(cache)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(p, target)
        return input_identity()
    username = cfg["data"].get("wrds_user")
    if not username or username == "your_wrds_username":
        raise FileNotFoundError(
            "Licensed raw data unavailable. Set data.local_cache or configure your WRDS username; no credentials are bundled."
        )
    import wrds

    codes = ",".join(map(str, cfg["data"]["codes"].values()))
    db = wrds.Connection(wrds_username=username)
    try:
        # Fetch before writing anything, so a failed download cannot appear complete.
        contracts = db.raw_sql(
            f"SELECT * FROM tr_ds_fut.wrds_contract_info WHERE contrcode IN ({codes})"
        )
        changes = db.raw_sql(f"SELECT * FROM tr_ds_fut.dsfutcontrchg WHERE contrcode IN ({codes})")
        prices = {
            code: db.raw_sql(
                "SELECT * "
                "FROM tr_ds_fut.wrds_fut_contract WHERE futcode IN "
                f"(SELECT futcode FROM tr_ds_fut.wrds_contract_info WHERE contrcode = {code})"
            )
            for code in cfg["data"]["codes"].values()
        }
    finally:
        db.close()
    (RAW / "prices").mkdir(parents=True, exist_ok=True)
    contracts.to_parquet(RAW / "contracts.parquet")
    changes.to_parquet(RAW / "contract_changes.parquet")
    for code, frame in prices.items():
        frame.to_parquet(RAW / "prices" / f"{code}.parquet")
    return input_identity()


def normalize_contracts(frame):
    c = frame.copy()
    required = ["futcode", "contrcode", "contract_year", "contract_month"]
    if not set(required).issubset(c):
        raise ValueError("Contract schema missing: " + str(sorted(set(required) - set(c))))
    if "ltd" not in c and "lasttrddate" in c:
        c["ltd"] = c["lasttrddate"]
    elif "ltd" in c and "lasttrddate" in c:
        a, b = pd.to_datetime(c.ltd), pd.to_datetime(c.lasttrddate)
        if (a.notna() & b.notna() & (a != b)).any():
            raise ValueError("Conflicting ltd and lasttrddate fields")
        c["ltd"] = a.fillna(b)
    dates = [
        name
        for name in ("ltd", "firstnoticedate", "firstdeliverydate", "deliverydate")
        if name in c
    ]
    if not dates:
        raise ValueError("No verified contract deadline fields")
    for name in dates:
        c[name] = pd.to_datetime(c[name], errors="coerce")
    c["deadline"] = c[dates].min(axis=1)
    c = c.drop_duplicates()
    if c.futcode.duplicated().any():
        raise ValueError("Conflicting duplicate contract metadata")
    return c


def normalize_prices(frame):
    p = frame.rename(columns={"date_": "date"}).copy()
    required = {"futcode", "date", "settlement", "volume"}
    if not required.issubset(p):
        raise ValueError("Price schema missing: " + str(sorted(required - set(p))))
    p["date"] = pd.to_datetime(p.date)
    p["settlement"] = pd.to_numeric(p.settlement, errors="raise")
    p["volume"] = pd.to_numeric(p.volume, errors="raise")
    p = p.drop_duplicates()
    if p.duplicated(["futcode", "date"]).any():
        raise ValueError(
            "Conflicting duplicate settlements; resolve against vendor, do not choose silently"
        )
    if (p.volume.dropna() < 0).any():
        raise ValueError("Negative volume")
    return p


@lru_cache(maxsize=None)
def calendar():
    p = normalize_prices(pd.read_parquet(RAW / "prices" / f"{CODES['CL']}.parquet"))
    return pd.DatetimeIndex(sorted(p.loc[p.settlement.notna(), "date"].unique()))


@lru_cache(maxsize=None)
def load_contracts(sym):
    c = normalize_contracts(pd.read_parquet(RAW / "contracts.parquet"))
    c = (
        c[(c.contrcode == CODES[sym]) & c.deadline.notna()]
        .dropna(subset=["contract_year", "contract_month"])
        .copy()
    )
    c["M"] = pd.PeriodIndex.from_fields(
        year=c.contract_year.astype(int), month=c.contract_month.astype(int), freq="M"
    )
    if c.M.duplicated().any():
        raise ValueError(f"{sym}: ambiguous contract identity for one delivery month")
    p = normalize_prices(pd.read_parquet(RAW / "prices" / f"{CODES[sym]}.parquet"))
    d = p.merge(c[["futcode", "M", "deadline"]], on="futcode", validate="many_to_one")
    d = d[d.settlement.notna()].sort_values(["M", "date"]).copy()
    d["settle"] = d.settlement.astype(float)
    cal = calendar()
    pos = cal.get_indexer(d.date)
    if (pos < 0).any():
        # Product-only sessions cannot be used for a joint pair; keep the calendar explicit.
        d = d.loc[pos >= 0].copy()
        pos = cal.get_indexer(d.date)
    previous = pd.DatetimeIndex([cal[i - 1] if i > 0 else pd.NaT for i in pos])
    lookup = d.set_index(["futcode", "date"]).volume
    d["vol_prev"] = lookup.reindex(pd.MultiIndex.from_arrays([d.futcode, previous])).to_numpy()
    d["stale"] = (d.groupby("M").settle.diff() == 0) & (d.volume == 0)
    return d[
        ["M", "futcode", "date", "settle", "volume", "vol_prev", "stale", "deadline"]
    ].reset_index(drop=True)


@lru_cache(maxsize=None)
def pair_panel(kind):
    d = load_contracts(LEGS[kind]).merge(
        load_contracts("CL"), on=["M", "date"], suffixes=("_p", "_c"), validate="one_to_one"
    )
    d["level"] = 42.0 * d.settle_p - d.settle_c
    d["deadline"] = d[["deadline_p", "deadline_c"]].min(axis=1)
    d = d[d.date <= d.deadline].sort_values(["M", "date"]).reset_index(drop=True)
    cal = calendar()
    pos = cal.get_indexer(d.date)
    d["left"] = cal.get_indexer(d.deadline, method="pad") - pos
    d["gap"] = (
        d.groupby("M")
        .date.transform(lambda s: pd.Series(cal.get_indexer(s), index=s.index).diff())
        .fillna(1)
        .astype(int)
    )
    d["obs"] = d.groupby("M").cumcount()
    d["vol_ok"] = (d.vol_prev_p > 0) & (d.vol_prev_c > 0)
    d["stale"] = d.stale_p | d.stale_c
    return d[
        [
            "M",
            "date",
            "futcode_p",
            "futcode_c",
            "level",
            "deadline",
            "left",
            "gap",
            "obs",
            "vol_ok",
            "stale",
        ]
    ]


def held_contracts(panel, need_left, need_obs=252):
    e = panel[panel.vol_ok & (panel.obs >= need_obs) & (panel.left >= need_left)]
    if e.empty:
        return pd.Series(dtype=object, index=pd.DatetimeIndex([], name="date"))
    return e.loc[e.groupby("date").deadline.idxmin()].set_index("date").M


def eligible(panel, date, need_left, need_obs=252):
    s = held_contracts(panel[panel.date == date], need_left, need_obs)
    return None if s.empty else s.iloc[0]


@lru_cache(maxsize=None)
def eligible_table(kind, need_left, need_obs=252):
    return held_contracts(pair_panel(kind), need_left, need_obs)


@lru_cache(maxsize=None)
def prior_constants(kind, need_left=26, window=252):
    p = pair_panel(kind).copy()
    g = p.groupby("M").level
    p["wm"] = g.transform(lambda s: s.rolling(window).mean())
    p["ws"] = g.transform(lambda s: s.rolling(window).std(ddof=0))
    el = eligible_table(kind, need_left, window)
    el = el.loc["2010-01-01":"2017-12-31"]
    if el.empty:
        raise ValueError(f"{kind}: no eligible development windows for fixed priors")
    rows = p.set_index(["date", "M"]).loc[list(zip(el.index, el.values))]
    mu, sd = float(rows.wm.median()), float(rows.ws.median())
    if not np.isfinite(mu) or not np.isfinite(sd) or sd <= 0:
        raise ValueError("Invalid development prior constants")
    return mu, sd


def specifications_audit():
    """Check dated, vendor/exchange-verified normalized metadata, never infer units from P&L."""
    path = RAW / "specifications.csv"
    if not path.exists():
        return {
            "verified": False,
            "reason": "Missing specifications.csv: symbol,effective_from,effective_to,quote_unit,contract_size,source",
        }
    s = pd.read_csv(path)
    required = {"symbol", "effective_from", "effective_to", "quote_unit", "contract_size", "source"}
    if not required.issubset(s):
        return {"verified": False, "reason": "Incomplete dated specification schema"}
    for name in ("effective_from", "effective_to"):
        s[name] = pd.to_datetime(s[name], errors="coerce")
    if s[["effective_from", "effective_to"]].isna().any().any():
        return {"verified": False, "reason": "Missing or invalid specification effective dates"}
    for sym in CODES:
        d = load_contracts(sym)
        specs = s[s.symbol == sym].sort_values("effective_from")
        if specs.empty or specs.source.isna().any():
            return {"verified": False, "reason": f"{sym}: missing specification provenance"}
        if (specs.effective_from > specs.effective_to).any() or (
            specs.effective_from.iloc[1:].to_numpy() <= specs.effective_to.iloc[:-1].to_numpy()
        ).any():
            return {"verified": False, "reason": f"{sym}: invalid or overlapping effective dates"}
        expected_unit, expected_size = ("USD/bbl", 1000) if sym == "CL" else ("USD/gal", 42000)
        if not ((specs.quote_unit == expected_unit) & (specs.contract_size == expected_size)).all():
            return {
                "verified": False,
                "reason": f"{sym}: units or multiplier require explicit normalization",
            }
        dates = pd.DataFrame({"date": sorted(d.date.unique())})
        match = pd.merge_asof(dates, specs, left_on="date", right_on="effective_from")
        if match.effective_to.isna().any() or (match.date > match.effective_to).any():
            return {"verified": False, "reason": f"{sym}: uncovered specification dates"}
    return {"verified": True, "source_sha256": paths.file_hash(path), "bundle_barrels": 1000}


def build(cfg):
    paths.ensure()
    rows = []
    c = normalize_contracts(pd.read_parquet(RAW / "contracts.parquet"))
    for kind in LEGS:
        p = pair_panel(kind)
        out = p.copy()
        out["M"] = out.M.astype(str)
        out.to_parquet(PROCESSED / f"pair_{kind}.parquet", index=False)
        for period, (start, end) in ((k, cfg["data"][k]) for k in ("dev", "val", "test")):
            q = p[p.date.between(start, end)]
            rows.append(
                {
                    "spread": kind,
                    "period": period,
                    "rows": len(q),
                    "contracts": q.M.nunique(),
                    "stale_rows": int(q.stale.sum()),
                    "nonpositive_lag_volume": int((~q.vol_ok).sum()),
                    "eligible_dates": len(held_contracts(q, 26, cfg["extension"]["window"])),
                }
            )
    pd.DataFrame(rows).to_csv(paths.EXT_T / "data_coverage.csv", index=False)
    audit = {
        "inputs": input_identity(),
        "specifications": specifications_audit(),
        "contracts_missing_deadline": int(c.deadline.isna().sum()),
        "contracts_missing_delivery_month": int(
            c[["contract_year", "contract_month"]].isna().any(axis=1).sum()
        ),
        "forward_fill": False,
        "lag_volume": "immediately previous CL trading session",
    }
    exclusions = []
    for row in c.itertuples():
        if pd.isna(row.deadline):
            exclusions.append({"futcode": row.futcode, "reason": "missing verified deadline"})
        if pd.isna(row.contract_year) or pd.isna(row.contract_month):
            exclusions.append({"futcode": row.futcode, "reason": "missing delivery month"})
    pd.DataFrame(exclusions, columns=["futcode", "reason"]).to_csv(
        paths.EXT_T / "data_exclusions.csv", index=False
    )
    quality = []
    for sym, code in CODES.items():
        raw = pd.read_parquet(RAW / "prices" / f"{code}.parquet")
        quality.append(
            {
                "symbol": sym,
                "raw_rows": len(raw),
                "exact_duplicate_rows": int(raw.duplicated().sum()),
                "missing_settlement": int(raw.settlement.isna().sum()),
                "missing_volume": int(raw.volume.isna().sum()),
                "negative_settlements_retained": int((raw.settlement < 0).sum()),
            }
        )
    pd.DataFrame(quality).to_csv(paths.EXT_T / "data_quality.csv", index=False)
    paths.write_json(paths.EXT_T / "data_audit.json", audit)
    return audit
