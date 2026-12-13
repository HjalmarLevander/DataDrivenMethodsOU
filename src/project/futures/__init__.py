"""Part C of the extension: Bertram bands driven by the MCMC posterior on futures butterflies (data <= 2017).

universe.py  markets, butterflies, contract-year instances, liquidity gate, engine input (needs the course's futspread)
select.py    the AR(1) pre-filter: trade a fly only if its 2000-10 data reject a random walk at p < 0.001
mcmc.py      the running-vol OU posterior on (kappa, mu, sigma), updated every session
engine.py    the daily $ book: posterior draws -> Bertram band per draw -> vote -> keep-80% fill -> exit at mu; margin
"""
