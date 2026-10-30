"""Stage 1: get the raw futures data (needed only for the extension, not for the replication).

Input:  a local copy of the WRDS Datastream contract tables (configs/config.yaml: data.local_cache), or a WRDS login.
Output: data/raw/contracts.parquet and data/raw/prices/<code>.parquet for crude oil, gasoline and heating oil.
Raw files are written once and never edited.
"""
from project import data, paths

paths.ensure()
data.get(paths.config())
print(f"raw data in {paths.RAW}")
