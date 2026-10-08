"""Step 1: is the posterior calibrated?  Coverage of its 90% interval for kappa and for the net rate at the
band we would trade, over repeated 252-day windows with known truth. Nominal = 0.90."""
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from ouspread.core.bertram import m_star, rate
from ouspread.core.ou import kappa_from_half_life as khl, simulate_ou
from ouspread.models.registry import create

S, C, W, REPS = 0.02, 0.003, 252, 100
MODELS = {"no-noise": ("kgrid0", {}), "noise": ("kgrid", {}), "noise+prior": ("kgrid", {"prior_sd": 1.5})}


def cell(hl, nf):
    out = {m: [] for m in MODELS}
    for r in range(REPS):
        rng = np.random.default_rng(r)
        y = simulate_ou(W, khl(hl), S, rng) + rng.normal(0, nf * S, W)
        y -= y.mean()
        for m, (name, kw) in MODELS.items():
            est = create(name, n_draws=500, **kw); p = est.fit(y, rng)
            band = float(m_star(p.s.mean(), C))
            (k_lo, k_hi), (r_lo, r_hi) = np.quantile(p.kappa, [.05, .95]), np.quantile(p.rate_draws(band, C), [.05, .95])
            out[m].append((k_lo <= khl(hl) <= k_hi, r_lo <= rate(band, khl(hl), S, C) <= r_hi, np.median(np.log(2) / p.kappa), est.diagnostics().get("noise_ratio", 0)))
    return [dict(hl=hl, noise=nf, model=m, cov_kappa=np.mean([a[0] for a in v]), cov_rate=np.mean([a[1] for a in v]),
                 med_hl=np.median([a[2] for a in v]), D_over_s=np.median([a[3] for a in v])) for m, v in out.items()]


rows = [r for rs in Parallel(n_jobs=-1)(delayed(cell)(hl, nf) for hl in (10, 20, 40, 80) for nf in (0, .5, 1.)) for r in rs]
df = pd.DataFrame(rows)
out = Path("results") / f"{datetime.now():%Y%m%d}_calibration"; out.mkdir(parents=True, exist_ok=True); df.to_csv(out / "coverage.csv", index=False)
pd.options.display.float_format = "{:.2f}".format
print(df.pivot_table(index=["hl", "noise"], columns="model", values=["cov_kappa", "cov_rate"]).to_string())
print("\nmedian fitted half-life (truth = hl) and D/s (truth = noise):")
print(df.pivot_table(index=["hl", "noise"], columns="model", values=["med_hl", "D_over_s"]).to_string())
