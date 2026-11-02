"""Project paths, canonical identities and reproducible run manifests."""

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import uuid
import platform
import sys
from importlib.metadata import version

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = Path(os.environ.get("OUSPREAD_RAW", DATA / "raw")).expanduser()
INTERIM, PROCESSED = DATA / "interim", DATA / "processed"
RESULTS = ROOT / "results"
REPL_T, REPL_F = RESULTS / "replication" / "tables", RESULTS / "replication" / "figures"
EXT_T, EXT_F = RESULTS / "extension" / "tables", RESULTS / "extension" / "figures"


def config(path=None):
    return yaml.safe_load(Path(path or ROOT / "configs/config.yaml").read_text())


def ensure():
    for p in (RAW, INTERIM, PROCESSED, REPL_T, REPL_F, EXT_T, EXT_F):
        p.mkdir(parents=True, exist_ok=True)


def json_value(value):
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, np.ndarray)):
        return [json_value(v) for v in value]
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(
            json_value(value), sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def source_identity():
    files = sorted(ROOT.glob("src/project/*.py")) + sorted(ROOT.glob("scripts/*.py"))
    files += [ROOT / "pyproject.toml", ROOT / "configs/config.yaml"]
    return fingerprint({str(p.relative_to(ROOT)): file_hash(p) for p in files if p.is_file()})


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_value(value), indent=2, sort_keys=True, allow_nan=False) + "\n")


def new_run(label, cfg, inputs=None):
    run_id = (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + "_"
        + label
        + "_"
        + uuid.uuid4().hex[:8]
    )
    out = EXT_T / run_id
    out.mkdir(parents=True)
    manifest = {
        "run_id": run_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "configuration": cfg,
        "configuration_sha256": fingerprint(cfg),
        "source_sha256": source_identity(),
        "inputs": inputs or {},
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.system(),
            "packages": {
                name: version(name)
                for name in ("numpy", "pandas", "scipy", "numba", "joblib", "matplotlib")
            },
            "joblib_cpu_limit": os.environ.get("LOKY_MAX_CPU_COUNT"),
            "argv": sys.argv,
        },
        "status": "running",
    }
    write_json(out / "manifest.json", manifest)
    return out, manifest


def finish_run(out, manifest, status="complete", **extra):
    manifest.update(status=status, **extra)
    figure_dir = EXT_F / Path(out).name
    manifest["figures"] = {
        str(p.relative_to(ROOT)): file_hash(p) for p in sorted(figure_dir.glob("*.png"))
    }
    manifest["outputs"] = {
        str(p.relative_to(out)): file_hash(p)
        for p in sorted(out.rglob("*"))
        if p.is_file() and p.name != "manifest.json"
    }
    write_json(out / "manifest.json", manifest)
