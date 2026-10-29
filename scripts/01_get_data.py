"""Copy (or pull from WRDS) the raw contract tables into data/raw."""
from project import data, paths

paths.ensure(); data.get(paths.config()); print("raw data in", paths.RAW)
