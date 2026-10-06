# Saved for later: first-order condition for the optimal entry m* (my derivation, NOT stated in Bertram 2010)

Setup: dX = -kappa X dt + sigma dW (mean 0), enter at -m, exit at +m, round-trip cost c. Bertram (2010) shows the optimum is symmetric (m = 2*theta - a; theta = 0), so one variable remains.

- E[T] (round trip) = (2*pi/kappa) * erfi(m*sqrt(kappa)/sigma)        [Bertram's formula with a = -m]
- R = 2m - c ;  expected return per unit time = R / E[T] = kappa (2m - c) / (2 pi erfi(u)),  u = m sqrt(kappa)/sigma = m/(sqrt(2) s),  s = sigma/sqrt(2 kappa)

First-order condition: d/dm [ (2m - c)/erfi(u) ] = 0, using d erfi(u)/du = (2/sqrt(pi)) e^{u^2}:
    erfi(u) = (2m - c) (sqrt(kappa)/sigma) (1/sqrt(pi)) e^{u^2}
Using Dawson's integral F(u) = e^{-u^2} * int_0^u e^{t^2} dt = (sqrt(pi)/2) e^{-u^2} erfi(u):

    m* = c/2 + sqrt(2) * s * F( m* / (sqrt(2) * s) )

Checks (numerical, 2 Oct 2026): unique root on (c/2, 20 s); matches the grid optimiser to ~6 digits
 (s=2%, c=0.3% -> m* = 0.012479 = 0.624 s; s=1%, c=0.1% -> 0.005417; s=3%, c=0.6% -> 0.020718; s=2%, c=1.2% -> 0.020668).
Consequence: m* depends on (kappa, sigma) only through s, and on c; kappa only rescales time (changes E[T] and the rate, not m*).
Caveat: this is the return-per-unit-time objective only; Bertram's Sharpe version (with a risk-free rate) was not derived here.
Verify against the paper before attributing anything to Bertram.
