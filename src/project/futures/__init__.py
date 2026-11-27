"""Stage 2: Bertram bands driven by the MCMC posterior on futures butterflies (development data only, <= 2017).

universe.py  markets, butterflies, contract-year instances, liquidity gate     (needs the course's futspread package)
select.py    the AR(1) pre-filter: trade a fly only if its pre-2011 data reject a random walk at p < 0.001
mcmc.py      the proposal's Metropolis-Hastings posterior on (kappa, mu, sigma), updated every session
engine.py    the daily loop: posterior draws -> Bertram band per draw -> 70% vote -> fill next close
"""
