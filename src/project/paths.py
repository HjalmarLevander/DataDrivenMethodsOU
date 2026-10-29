"""Project-relative paths (no absolute paths in code)."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DATA, RAW, INTERIM, PROCESSED = ROOT / "data", ROOT / "data" / "raw", ROOT / "data" / "interim", ROOT / "data" / "processed"
RESULTS = ROOT / "results"
REPL_T, REPL_F = RESULTS / "replication" / "tables", RESULTS / "replication" / "figures"
EXT_T, EXT_F = RESULTS / "extension" / "tables", RESULTS / "extension" / "figures"


def config() -> dict:
    return yaml.safe_load((ROOT / "configs" / "config.yaml").read_text())


def ensure() -> None:
    for p in (RAW, INTERIM, PROCESSED, REPL_T, REPL_F, EXT_T, EXT_F):
        p.mkdir(parents=True, exist_ok=True)
