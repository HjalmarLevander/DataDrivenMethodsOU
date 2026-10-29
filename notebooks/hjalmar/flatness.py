"""How much does getting m* wrong actually cost?

If the rate surface is flat near the optimum, better estimation of s is worth
nothing and the whole premise collapses. This is the cheapest decisive test.
"""
import numpy as np
from ouspread.core.bertram import m_star, rate

k, s = np.log(2) / 20, 0.02
print(f"{'cost':>7} {'m*/s':>7} | rate loss from using m = f x m*")
print(f"{'':>7} {'':>7} | " + "".join(f"{f:>8.2f}x" for f in [0.5, 0.75, 1.25, 1.5, 2.0]))
for c in [0.0005, 0.003, 0.01, 0.02]:
    m = float(m_star(s, c))
    best = rate(m, k, s, c)
    row = "".join(f"{100*(1-rate(f*m, k, s, c)/best):8.1f}%" for f in [0.5, 0.75, 1.25, 1.5, 2.0])
    print(f"{c:7.4f} {m/s:7.2f} | {row}")

print("\nIf s itself is misestimated by a factor g (the realistic error):")
print(f"{'cost':>7} | " + "".join(f"{g:>8.2f}x" for g in [0.5, 0.7, 1.4, 2.0]))
for c in [0.0005, 0.003, 0.01, 0.02]:
    best = rate(float(m_star(s, c)), k, s, c)
    # believe s_hat = g*s, trade m*(s_hat), but earn at the TRUE s
    row = "".join(f"{100*(1-rate(float(m_star(g*s, c)), k, s, c)/best):8.1f}%"
                  for g in [0.5, 0.7, 1.4, 2.0])
    print(f"{c:7.4f} | {row}")

print("\nEverything depends on the one dimensionless number chat = c/(sqrt2 s).")
print("Rate loss from a 1.5x error in s-hat, vs chat:")
print(f"{'chat':>7} {'m*/s':>7} {'loss':>8}  (c/s shown for s=2%)")
for ch in [0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5]:
    c = ch * np.sqrt(2) * s
    best = rate(float(m_star(s, c)), k, s, c)
    loss = 100 * (1 - rate(float(m_star(1.5 * s, c)), k, s, c) / best)
    print(f"{ch:7.2f} {float(m_star(s,c))/s:7.2f} {loss:7.1f}%   c={c*1e4:5.1f}bp")
