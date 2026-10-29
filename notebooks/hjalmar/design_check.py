"""Would Bertram's own timing fit the proposal's rules on these spreads, if the reversion were real?

Parameters from the real gasoline crack (front contract daily sd ~0.72 $/bbl; 252d fits give half-lives ~35d), proposal
cost c = $0.05/bbl. For each half-life: chat = c/(sqrt2 s), m*, the continuous-time mean leg time (-m to +m, Bertram),
the same leg measured on a DAILY-sampled OU (what a settlement-price trader sees), and the share of legs that finish
inside the proposal's 20-session holding limit.
"""
import numpy as np
from ouspread.core.bertram import m_star, mean_round_trip_time
from ouspread.core.ou import simulate_ou

SDD, C = 0.72, 0.05
rng = np.random.default_rng(0)
for hl in (20, 35, 60):
    k = np.log(2) / hl; s = SDD / np.sqrt(2 * (1 - np.exp(-k))); m = float(m_star(s, C))
    x, side, t0, legs = simulate_ou(400_000, k, s, rng), 0, 0, []
    for t, v in enumerate(x):                                    # long at -m, switch at +m, switch back at -m
        if side == 0 and v <= -m: side, t0 = 1, t
        elif side == 1 and v >= m: legs.append(t - t0); side, t0 = -1, t
        elif side == -1 and v <= -m: legs.append(t - t0); side, t0 = 1, t
    legs = np.array(legs)
    print(f"half-life {hl:2d}d: s {s:4.2f} $/bbl, chat {C / np.sqrt(2) / s:.3f}, m* {m:.2f} $/bbl = {m / s:.2f} s, "
          f"leg: Bertram {mean_round_trip_time(m, k, s) / 2:5.1f}d, daily {legs.mean():5.1f}d, within 20 sessions {np.mean(legs <= 20):.0%}")
