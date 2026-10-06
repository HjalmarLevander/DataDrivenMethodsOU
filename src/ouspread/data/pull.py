"""Data pulling  --  OWNER: <unassigned>

STATUS: stub. Implement the loaders below.

ONE RULE, AND IT IS NOT NEGOTIABLE: build spreads from CONTRACT-LEVEL futures,
never from a vendor's "continuous" or back-adjusted series.

A continuous futures series splices different delivery months together. At each
splice the level jumps by the roll yield, and that jump is not a price anyone
could have traded. A spread built from such series inherits those jumps as
large, regular, mean-reverting-looking moves, and a backtest will happily
monetise them. This produces a strategy that looks profitable and is not. It is
the single most expensive mistake available in this project.

The correct construction
------------------------
1. Hold a specific delivery month, the same one across all legs of the spread.
2. Roll out when the front contract is within N days of last trade (N >= 25).
3. Measure each day's change WITHIN the contracts held that day. Never difference
   across a roll boundary.
4. Charge an explicit roll cost on every roll, on every leg.

Anything that cannot be expressed that way does not go in the paper.

Spreads of interest (dollar terms)
----------------------------------
    3-2-1 crack   = (2 * RB * 42 + HO * 42 - 3 * CL) / 3
    gasoline crack= RB * 42 - CL
    heating crack = HO * 42 - CL
    soybean crush = 0.022 * meal + 0.11 * oil - soybeans / 100
    Brent - WTI   = BRN - CL
    calendar      = same commodity, two delivery months

Caching: write raw pulls under data/raw/ and never modify them in place. Derived
series go in data/processed/ and must be reproducible from raw by code in this
module, so a reviewer can delete processed/ and regenerate it.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

__all__ = ["RAW_DIR", "PROCESSED_DIR", "load_contracts", "build_spread", "roll_schedule"]

REPO_ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = REPO_ROOT / "data" / "raw"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"


def load_contracts(symbol: str) -> "object":
    """Load contract-level daily prices for `symbol` (e.g. 'CL').

    Expected columns: contract_id, delivery_month, date, settle, volume,
    open_interest, last_trade_date. Returns a DataFrame.
    """
    raise NotImplementedError("data.pull.load_contracts: see module docstring")


def roll_schedule(contracts, min_days_to_expiry: int = 25):
    """Which contract is held on each date, given the roll rule.

    Return this as its own object rather than folding it into `build_spread`:
    the roll schedule is the thing most likely to be wrong, so it has to be
    independently inspectable and testable.
    """
    raise NotImplementedError("data.pull.roll_schedule: see module docstring")


def build_spread(name: str, min_days_to_expiry: int = 25,
                 roll_cost: float = 0.0):
    """Build a roll-aware spread series plus the roll dates and costs.

    Returns (dates, spread_level, roll_mask). `roll_mask[t]` is True where a
    roll happened, and the backtest must NOT take a price difference across
    those days.
    """
    raise NotImplementedError("data.pull.build_spread: see module docstring")
