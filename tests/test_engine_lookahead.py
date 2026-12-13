"""Leakage guard for the futures engine: wreck every price after day t and nothing decided at or before t may change
(signals, fills, sizes, the daily book log)."""
import numpy as np
import pytest
from synth import cfg, fly, window

from project.futures.engine import Engine
from project.models import simulate_ou


def run(G, method, c):
    e = Engine(G, *window(G), method=method, cfg=c)
    L, T = e.run()
    opened = [(p.fly.name, p.f, p.lots) for p in e.open.values()]
    done = [(r.fly, r.entry, r.lots) for r in T.itertuples()] if len(T) else []
    return L, done, opened


@pytest.mark.parametrize("method", ["mle", "mcmc"])
def test_future_prices_do_not_change_past_decisions(method):
    c = cfg()
    c["posterior"]["draws"] = 64
    rng = np.random.default_rng(0)
    G = [fly(i, simulate_ou(220, np.log(2) / 8, 1.5, rng)) for i in range(3)]
    L0, done0, _ = run(G, method, c)
    for cut in (90, 150):
        H = [dict(g) for g in G]
        for g in H:
            for k in ("y1", "vol", "scan"):
                g[k] = g[k].copy()
            g["y1"][cut + 1:] += rng.normal(0, 3, len(g["y1"]) - cut - 1) + 5.0
            g["vol"][cut + 1:] *= 0.01
            g["scan"][cut + 1:] *= 10
        L1, done1, _ = run(H, method, c)
        day = G[0]["date"][cut]
        assert L0[L0.index <= day].equals(L1[L1.index <= day]), (method, cut)
        before = lambda d, day=day: sorted(x for x in d if x[1] <= day)
        assert before(done0) == before(done1), (method, cut)
    assert len(done0) > 0
