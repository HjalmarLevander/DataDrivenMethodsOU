"""Compatibility data API; normalized fixed-pair data live in project.data."""

from project.paths import ROOT as REPO_ROOT, RAW as RAW_DIR
from project.data import (
    CODES,
    load_contracts,
    pair_panel,
    calendar,
    eligible,
    eligible_table,
    prior_constants,
)
