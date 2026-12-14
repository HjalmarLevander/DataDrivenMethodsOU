"""Futures butterflies from the course's futspread data, bars and expiries <= 2017-12-31.  Later data is read only by
load("oos"), which needs flies.run_oos: true in the config AND OOS_CONFIRM=yes; the universe itself (liquid months,
first-notice gaps) stays fixed on <= 2017.

Markets   futspread's 46 curated series minus the four crack instruments (a margin, not a price) and RTY / LBR (no
          history before 2018).
Months    liquid delivery months: median peak open interest >= 5% of the busiest month (contract years 2005-2017).
Flies     every three consecutive liquid months, traded as leg1 - 2 leg2 + leg3 (y1 = leg1 + leg3, y2 = 2 leg2).
Instance  one per front contract year: up to 2 years of history before the front leg's expiry (first notice, imputed
          where missing); the last 2 sessions dropped.
Gate      a leg is live when its 20-session median volume >= 20 contracts; an entry needs every leg live and traded on
          the signal day (no stale settlements; the feed's open interest is unreliable, so volume is used).
"""
import os
import zlib

import numpy as np
import pandas as pd
from futspread.codes import NUM_TO_MONTH_CODE, ComboSpec, Leg
from futspread.instances import build_instance, instance_legs, load_contracts, load_prices
from futspread.universe import POINT_VALUE, UNIVERSE, contrcode_for

CUT, SPLIT = pd.Timestamp("2017-12-31"), pd.Timestamp("2010-12-31")
DATA_END = CUT          # prices are read up to DATA_END; universe decisions (liquid months, first-notice gaps) use <= CUT


def open_oos(end, run_oos):
    """Extend the price data past CUT for the one out-of-sample run.  Refuses unless run_oos and OOS_CONFIRM=yes."""
    global DATA_END
    if not run_oos or os.environ.get("OOS_CONFIRM") != "yes":
        raise SystemExit("2018+ is the locked out-of-sample period: needs flies.run_oos: true and OOS_CONFIRM=yes")
    DATA_END = pd.Timestamp(end)


VOL_MIN, WIN, MIN_SHARE = 20, 20, 0.05
TICKERS = [t for t in UNIVERSE.ticker if t not in {"ARE", "RBB", "HOB", "GZ", "RTY", "LBR"}]
SECTOR = dict(zip(UNIVERSE.ticker, UNIVERSE.sector))


def seed(*key):
    return zlib.crc32("|".join(map(str, key)).encode())


def contracts(tk):
    info = load_contracts(tk).copy()
    lt, fn = pd.to_datetime(info.lasttrddate), pd.to_datetime(info.firstnoticedate)
    gap = (lt - fn).dt.days.where(fn.notna() & (fn < lt) & (lt <= CUT))
    g = gap.groupby(info.contract_month.to_numpy())
    med = g.median().where(g.count() >= 5).reindex(info.contract_month).to_numpy()
    fix = ~info.ltd_is_fnd.fillna(False).astype(bool).to_numpy() & (med > 0)
    info.loc[fix, "ltd"] = pd.to_datetime(info.ltd[fix]) - pd.to_timedelta(med[fix], "D")
    return info


def prices(tk):
    return {int(k): v[(v.date <= DATA_END) & (v.settlement > 0)] for k, v in load_prices(contrcode_for(tk)).items()}


def liquid(info, px):
    rows = [(r.contract_month, px[int(r.futcode)].oi.max()) for r in info.itertuples()
            if r.contract_year >= 2005 and pd.Timestamp(r.ltd) <= CUT and int(r.futcode) in px]
    peak = pd.DataFrame(rows, columns=["m", "oi"]).groupby("m").oi.median()
    return [NUM_TO_MONTH_CODE[m] for m in sorted(peak[peak >= MIN_SHARE * peak.max()].index)]


def flies(tk, months):
    n = len(months)
    return [ComboSpec(tk, tuple(Leg(months[(i + j) % n], 0) for j in range(3))) for i in range(n)] if n >= 3 else []


def instances(spec, info, px):
    out = []
    for yr in sorted(info.contract_year.unique()):
        legs = instance_legs(info, spec, int(yr))
        if legs is None or pd.Timestamp(legs[0]["ltd"]) > DATA_END:
            continue
        d = build_instance(spec, legs, px, lookback_years=2)
        if d is None or d.ltd_gap_days.iloc[0] > 7:
            continue
        d = d[d.td_to_ltd <= -2]
        vol = d[[f"l{i}_volume" for i in (1, 2, 3)]].astype(float).fillna(0)
        live = (vol.rolling(WIN).median().min(axis=1) >= VOL_MIN).to_numpy()
        if not live.any():
            continue
        k = int(live.argmax())
        d, ok = d.iloc[k:], (live & (vol.min(axis=1).to_numpy() > 0))[k:]
        if len(d) < 60:
            continue
        s1, s2, s3 = (d[f"l{i}_settlement"].to_numpy(float) for i in (1, 2, 3))
        out.append({"year": int(yr), "date": d.date.to_numpy(), "y1": s1 + s3, "y2": 2 * s2, "dte": d.td_to_ltd.to_numpy(), "ok": ok})
    return out


def resampled(g, rng):
    """Random-walk null: the year's daily moves drawn with replacement from its real start (not a permutation, which keeps
    the real endpoint and makes the path a bridge)."""
    i = rng.integers(0, len(g["y1"]) - 1, len(g["y1"]) - 1)
    walk = lambda y: y[0] + np.r_[0.0, np.diff(y)[i].cumsum()]
    return dict(g, y1=walk(g["y1"]), y2=walk(g["y2"]))


# ---------------------------------------------------------------- engine input: one dict per fly-year, prior from earlier years
def load(period, cfg, markets=None):
    """Fly-years of the selected flies (cfg["select"]["file"]) whose front leg expires in `period`, each with its prior
    sums from the earlier contract years (scaled to posterior.prior_n sessions), leg volumes and margin scanning range."""
    from project.paths import ROOT

    from .mcmc import vsums
    lo, hi = cfg["periods"][period]
    if period == "oos":
        open_oos(hi, cfg["run_oos"])
    first, last = {"train": (None, SPLIT), "test": (SPLIT, CUT), "oos": (CUT, DATA_END)}[period]
    first, last = (None if d is None else np.datetime64(d) for d in (first, last))
    sel = pd.read_csv(ROOT / cfg["select"]["file"]).query("selected")
    out = []
    for tk, q in sel.groupby("ticker"):
        if markets and tk not in markets:
            continue
        info, px, pv = contracts(tk), prices(tk), POINT_VALUE[tk]
        for spec in flies(tk, liquid(info, px)):
            if spec.code not in set(q.fly):
                continue
            allin = instances(spec, info, px)
            seed_ = int(np.random.default_rng(seed(spec.code, 0, 3)).integers(2 ** 63))
            for g in allin:
                earlier = [e for e in allin if e["date"][-1] < g["date"][0]]
                end = g["date"][-1]                                    # a fly-year belongs to the period it expires in
                if not earlier or (first is not None and end <= first) or end > last:
                    continue
                parts = [vsums(e["y1"] - e["y2"]) for e in earlier]
                W, N, L = (sum(p[i] for p in parts) for i in range(3))
                f = min(1.0, cfg["posterior"]["prior_n"] / N)
                out.append(dict(g, fly=spec.code, tk=tk, pv=pv, prior=(W * f, N * f, L * f), seed=seed_,
                                vol=_legs_volume(spec, info, px, g), scan=_scan(earlier, g, **cfg["margin"]["scan"])))
    last_day = max(g["date"][-1] for g in out)
    assert period == "oos" or last_day <= np.datetime64("2017-12-31"), f"data after 2017 was loaded ({last_day})"
    return out, np.datetime64(lo), np.datetime64(hi)


def _legs_volume(spec, info, px, g):
    """20-session median volume of each leg (causal), on the fly-year's dates."""
    d = build_instance(spec, instance_legs(info, spec, g["year"]), px, lookback_years=2)
    d = d[d.td_to_ltd <= -2]
    v = d[[f"l{i}_volume" for i in (1, 2, 3)]].astype(float).fillna(0).rolling(WIN).median()
    v.index = pd.DatetimeIndex(d.date)
    return v.reindex(pd.DatetimeIndex(g["date"])).to_numpy()


def _scan(earlier, g, h, q, win):
    """SPAN-like scanning range of the fly (price units, per lot), causal: the q-quantile of |X_t - X_(t-h)| over the
    last `win` h-session moves known at each close, continuing from the two previous contract years."""
    def mv(e):
        x = e["y1"] - e["y2"]
        return np.abs(x[h:] - x[:-h])
    prev = [mv(e) for e in sorted(earlier, key=lambda e: e["date"][-1])[-2:]]
    cur = np.r_[np.full(h, np.nan), mv(g)]
    s = pd.Series(np.r_[np.concatenate(prev) if prev else [], cur]).rolling(win, min_periods=50).quantile(q)
    return s.to_numpy()[-len(cur):]
