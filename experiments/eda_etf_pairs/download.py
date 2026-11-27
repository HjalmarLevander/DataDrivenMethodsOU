"""Daily prices for the ETF / stock pair universe (free public data via yfinance, dividend-adjusted).

Run with the kalman-pairs-spread venv (it has yfinance):  ~/kalman-pairs-spread/.venv/bin/python download.py
Output: data/{open,high,low,close,volume}.csv (dates x tickers).
"""
from pathlib import Path

import yfinance as yf

from universe import PAIRS

tickers = sorted({t for a, b, _ in PAIRS for t in (a, b)} | {"SPY", "^VIX", "XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"})
d = yf.download(tickers, start="2003-01-01", end="2026-11-07", auto_adjust=True, progress=False, threads=True)
Path("data").mkdir(exist_ok=True)
for f in ("Open", "High", "Low", "Close", "Volume"):
    d[f].to_csv(f"data/{f.lower()}.csv")
first = d["Close"].apply(lambda s: s.first_valid_index())
print(f"{len(tickers)} tickers, {d.index.min().date()} -> {d.index.max().date()}")
print(first.sort_values().to_string())
