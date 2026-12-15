"""Futures butterflies from the course's futspread data, bars and expiries <= 2017-12-31.  Later data is read only by
a run past 2017: 2018-20 (the registered out-of-sample test) or 2021-25 (the second holdout,
report/freeze/holdout_2021-25.md).  2026 is refused: its contract years are incomplete.  The
universe itself (liquid months,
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
import zlib

import numpy as np
import pandas as pd
from futspread.codes import NUM_TO_MONTH_CODE, ComboSpec, Leg
from futspread.instances import build_instance, instance_legs, load_contracts, load_prices
from futspread.universe import POINT_VALUE, UNIVERSE, contrcode_for

CUT, SPLIT = pd.Timestamp("2017-12-31"), pd.Timestamp("2010-12-31")
DATA_END = CUT          # prices are read up to DATA_END; universe decisions (liquid months, first-notice gaps) use <= CUT
OOS_END = pd.Timestamp("2025-12-31")      # last year with complete contract years (data ends Apr-Nov 2026)


def open_oos(end):
    """Extend the price data past CUT, up to 2025 at most (2026 contract years are incomplete)."""
    global DATA_END
    if pd.Timestamp(end) > OOS_END:
        raise SystemExit("years up to 2025 only: 2026 contract years are incomplete")
    DATA_END = max(DATA_END, pd.Timestamp(end))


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


def liquid(info, px, cut=CUT, first_year=2005):
    """Liquid delivery months: median peak open interest >= MIN_SHARE of the busiest month, over contract years from
    first_year (None = all) whose last trading day is <= cut.  Annual re-selection passes cut = Dec 31 of Y-1."""
    import warnings
    rows = [(r.contract_month, px[int(r.futcode)].oi.max()) for r in info.itertuples()
            if (first_year is None or r.contract_year >= first_year) and pd.Timestamp(r.ltd) <= cut
            and int(r.futcode) in px]
    if not rows:
        return []
    with warnings.catch_warnings():                 # months with no open interest at all: median of nothing, dropped
        warnings.simplefilter("ignore", RuntimeWarning)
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
def load(period, cfg, markets=None, progress=False):
    """Fly-years of the selected flies whose front leg expires in `period` (a name in cfg["periods"], or a (lo, hi)
    pair of dates up to 2025-12-31), each with its prior sums from the earlier contract years (scaled to
    posterior.prior_n sessions), leg volumes and margin scanning range.  Fly list: select.file (chosen on 2000-10)
    for years up to 2017; select.oos_file (the same test on contract years up to 2017, as registered) for 2018-25."""
    from project.paths import ROOT

    from .mcmc import vsums
    if isinstance(period, str):                                       # a named period: train | test | oos
        lo, hi = cfg["periods"][period]
        first, last = {"train": (None, SPLIT), "test": (SPLIT, CUT), "oos": (CUT, DATA_END)}[period]
    else:                                                             # (lo, hi): fly-years expiring in (lo, hi]
        lo, hi = period
        if pd.Timestamp(lo) < CUT < pd.Timestamp(hi):
            raise SystemExit("a run cannot span 2017 and 2018 (each side has its own fly list): end <= 2017 or start >= 2018")
        first, last = lo, hi
    oos = pd.Timestamp(hi) > CUT
    if oos:
        open_oos(hi)
        last = DATA_END if period == "oos" else last
    first, last = (None if d is None else np.datetime64(d) for d in (first, last))
    c = cfg["select"]
    annual = c.get("mode", "fixed") == "annual"
    if annual:                                                        # one list per trading year, each on data <= Y-1
        from .select import annual_lists
        years = range(pd.Timestamp(lo).year + 1 if pd.Timestamp(lo).is_year_end else pd.Timestamp(lo).year,
                      pd.Timestamp(hi).year + 1)
        sel = annual_lists(years, cfg)
        listed = {(f, y) for f, y in zip(sel.fly[sel.selected], sel.year[sel.selected])}
        sel = sel[sel.selected]
    else:
        path = ROOT / (c["oos_file"] if oos else c["file"])
        if not path.exists():
            from .select import select_flies
            print(f"selecting flies on contract years up to {c['oos_end' if oos else 'end']} (once, a few minutes) ...",
                  flush=True)
            select_flies({**cfg, "select": {**c, "file": str(path), "end": c["oos_end"] if oos else c["end"]}})
        sel = pd.read_csv(path).query("selected")
    out, groups = [], [(tk, q) for tk, q in sel.groupby("ticker") if not markets or tk in markets]
    for n, (tk, q) in enumerate(groups):
        if progress:
            progress(n, len(groups), tk)
        info, px, pv = contracts(tk), prices(tk), POINT_VALUE[tk]
        if annual:                                                    # every fly that some year's list holds
            specs = {sp.code: sp for y in sorted(set(q.year))
                     for sp in flies(tk, liquid(info, px, pd.Timestamp(f"{y - 1}-12-31"), None))}
            specs = [specs[f] for f in sorted(set(q.fly))]
        else:
            specs = [sp for sp in flies(tk, liquid(info, px)) if sp.code in set(q.fly)]
        for spec in specs:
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
                extra = {}
                if annual:                                             # entries only in years whose list holds the fly
                    on = np.array([(spec.code, int(y)) in listed for y in pd.DatetimeIndex(g["date"]).year])
                    if not on.any():
                        continue
                    extra["listed"] = on
                out.append(dict(g, fly=spec.code, tk=tk, pv=pv, prior=(W * f, N * f, L * f), seed=seed_,
                                vol=_legs_volume(spec, info, px, g), scan=_scan(earlier, g, **cfg["margin"]["scan"]),
                                **extra))
    last_day = max(g["date"][-1] for g in out)
    assert oos or last_day <= np.datetime64("2017-12-31"), f"data after 2017 was loaded ({last_day})"
    if progress:
        progress(len(groups), len(groups), "")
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
