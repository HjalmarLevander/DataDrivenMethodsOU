"""The extension on futures butterflies: Bertram's bands with the OU parameters estimated, MCMC against MLE.

universe.py  markets, butterflies, contract-year instances, liquidity gate, engine input (needs the course's futspread)
select.py    the AR(1) pre-filter: trade a fly only if its earlier data reject a random walk at p < 0.001
mcmc.py      the running-vol OU posterior on (kappa, mu, sigma, beta), updated every session
engine.py    the daily $ book: posterior draws -> Bertram band per draw -> vote -> keep-80% fill -> exit at mu; margin
runs.py      every engine run saved once in results/extension/runs/ and reused
deck.py      the tables behind the presentation (scripts/04_extend.py, parts C-H)
"""
