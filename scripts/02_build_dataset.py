"""Stage 2: build the crack spreads from the raw contracts (needed only for the extension).

Input:  data/raw/ (from stage 1).
Output: data/processed/pair_G.parquet (gasoline crack 42 RB - CL) and pair_D.parquet (distillate crack 42 HO - CL):
        one row per delivery month and date, with the spread, sessions to expiry, prior history and liquidity.
"""
from project import data, paths

paths.ensure()
data.build(paths.config())
print(f"spread panels in {paths.PROCESSED}")
