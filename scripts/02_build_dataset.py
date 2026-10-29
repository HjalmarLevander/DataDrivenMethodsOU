"""Build the fixed-contract crack-spread panels in data/processed."""
from project import data, paths

paths.ensure(); data.build(paths.config()); print("panels in", paths.PROCESSED)
