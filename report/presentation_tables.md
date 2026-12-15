# Tables for the presentation

All books: $1M, 5% of the book per trade, 10x maximum gross leverage, +0 tick unless stated. Sharpe is daily, annualised,
no risk-free rate. t: plain t of the mean daily return (= Sharpe x sqrt(years)). HAC t: the same with Newey-West
standard errors, 21 lags; the pre-registered 2018-20 test used HAC t > 2. HAC is higher here because daily book
returns are slightly negatively autocorrelated (open trades win back part of a loss within a few days).

## 1. Main results

| Period | Book | Trades | Sharpe | Return / yr | Max DD | Avg leverage | t | HAC t | bp / trade | Win | Margin calls |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2000-10, selection (in sample) | MCMC | 805 | 2.24 | 5.5% | 2.2% | 4.7x | 7.39 | 8.12 | 18.9 | 86% | 0 |
| | MLE | 917 | 2.04 | 5.0% | 2.7% | 5.6x | 6.74 | 7.67 | 16.0 | 85% | 0 |
| 2011-17, validation | MCMC | 388 | 1.74 | 4.1% | 2.2% | 5.6x | 4.66 | 5.24 | 16.6 | 85% | 0 |
| | MLE | 472 | 1.85 | 4.4% | 2.2% | 6.3x | 4.96 | 5.62 | 15.0 | 84% | 0 |
| **2018-20, out of sample** | **MCMC** | **97** | **0.97** | **2.3%** | **2.4%** | **4.6x** | **1.70** | **2.05** | **14.6** | **77%** | **0** |
| | MLE | 148 | 0.86 | 2.4% | 2.5% | 6.8x | 1.50 | 1.94 | 11.4 | 77% | 0 |

Source: `results/extension/tables/C_books.csv` (2000-17) and the 2018-20 run (`--start 2018 --end 2020`).

## 2. Leverage is a pure multiplier (MLE, 2011-17)

| `--lev` | Trades | Sharpe | t | HAC t | Return / yr | Avg leverage |
|---|---|---|---|---|---|---|
| 10 | 472 | 1.85 | 4.96 | 5.62 | 4.4% | 6.3x |
| 40 | 472 | 1.85 | 4.96 | 5.62 | 17.4% | 25.1x |

Same trades, same entries, exits and stops; every position x 4. Sharpe and t do not change; return, drawdown and margin
scale with leverage.

## 3. Vote (MCMC, 2000-10 only)

| Vote | Trades | Sharpe | Return / yr | Max DD | bp / trade | Win | t | HAC t |
|---|---|---|---|---|---|---|---|---|
| 0.3 | 1060 | 1.99 | 5.1% | 2.3% | 14.4 | 83% | 6.57 | 8.17 |
| 0.4 | 919 | 2.17 | 5.5% | 2.0% | 17.2 | 85% | 7.17 | 8.28 |
| **0.5 (ours)** | **805** | **2.24** | **5.5%** | **2.2%** | **18.9** | **86%** | **7.39** | **8.12** |
| 0.6 | 684 | 2.22 | 5.0% | 2.4% | 20.2 | 85% | 7.34 | 8.16 |
| 0.7 | 579 | 2.10 | 4.5% | 1.7% | 19.8 | 86% | 6.95 | 8.00 |
| 0.8 | 457 | 1.73 | 3.3% | 2.1% | 18.5 | 86% | 5.72 | 6.92 |
| 0.9 | 351 | 1.56 | 2.4% | 1.5% | 18.0 | 86% | 5.15 | 6.08 |

0.5 is the in-sample optimum, on a flat plateau from 0.4 to 0.6. A lower vote takes trades with a thinner edge; a higher
one skips good trades.

## 4. Size per trade (MCMC, 2000-10 only, 10x cap)

| % of book per trade | Trades | Sharpe | Return / yr | Max DD | Avg leverage | Peak leverage | t | HAC t |
|---|---|---|---|---|---|---|---|---|
| 2.5% | 803 | 2.34 | 3.2% | 1.3% | 2.6x | 5.8x | 7.74 | 8.75 |
| 3.3% | 805 | 2.37 | 4.1% | 1.6% | 3.3x | 7.7x | 7.81 | 8.64 |
| **5% (ours)** | **805** | **2.24** | **5.5%** | **2.2%** | **4.7x** | **10.0x** | **7.39** | **8.12** |
| 7.5% | 797 | 2.00 | 6.8% | 3.0% | 6.2x | 10.9x | 6.62 | 7.40 |
| 10% | 760 | 1.91 | 7.3% | 3.5% | 6.9x | 11.0x | 6.32 | 7.54 |
| 20% | 694 | 1.78 | 9.0% | 4.4% | 7.9x | 11.7x | 5.88 | 7.47 |

Bigger trades earn more only because they hold more leverage, at a lower Sharpe: the 10x cap fills sooner, so the book
holds fewer, larger positions. A small size plus `--lev` gives the same return at a smaller drawdown. 5% was fixed
before 2018-20 was run and is kept; 3.3% was slightly better in sample.

Figures: `results/extension/figures/D_sensitivity.png` (tables 3-4), `C_equity.png` (2000-17) and
`C_oos_2018-2020.png` (2018-20: equity, drawdown, leverage, margin).

## 5. Year by year

Return: compounded, per year (the "all" row is per year over the whole period). Sortino: mean daily return over
the root-mean-square of the negative days, annualised. Calmar: return per year / max drawdown. Max DD within the
year, from the equity at the start of the year. Trades are counted in the year they close. Source:
`results/extension/tables/C_yearly.csv` and `oos_2018-20_{mcmc,mle}_yearly.csv`; any run prints this table.
The "all" return is compounded, so it can differ by 0.1 from table 1, which uses the mean daily return x 252. 2000 is
a part year (the first trades are in spring) and is not annualised.

### 2018-20, out of sample, MCMC

| Year | Trades | Return | Sharpe | Sortino | Max DD | Calmar | t | HAC t | Win |
|---|---|---|---|---|---|---|---|---|---|
| 2018 | 21 | 1.3% | 0.59 | 0.89 | 1.5% | 0.87 | 0.60 | 0.72 | 76% |
| 2019 | 26 | 3.3% | 1.70 | 2.68 | 1.2% | 2.81 | 1.72 | 2.40 | 77% |
| 2020 | 50 | 2.3% | 0.80 | 1.17 | 2.4% | 0.95 | 0.81 | 0.93 | 78% |
| **all** | **97** | **2.3%** | **0.97** | **1.46** | **2.4%** | **0.95** | **1.70** | **2.05** | **77%** |

### 2018-20, out of sample, MLE

| Year | Trades | Return | Sharpe | Sortino | Max DD | Calmar | t | HAC t | Win |
|---|---|---|---|---|---|---|---|---|---|
| 2018 | 44 | 2.3% | 0.91 | 1.39 | 1.6% | 1.42 | 0.92 | 0.86 | 82% |
| 2019 | 36 | 3.3% | 1.52 | 2.34 | 1.1% | 2.87 | 1.53 | 1.76 | 67% |
| 2020 | 68 | 1.7% | 0.47 | 0.62 | 2.5% | 0.67 | 0.47 | 0.92 | 79% |
| **all** | **148** | **2.4%** | **0.86** | **1.20** | **2.5%** | **0.98** | **1.50** | **1.94** | **77%** |

### 2011-17, validation, MCMC

| Year | Trades | Return | Sharpe | Sortino | Max DD | Calmar | t | HAC t | Win |
|---|---|---|---|---|---|---|---|---|---|
| 2011 | 88 | 5.5% | 2.21 | 3.45 | 2.2% | 2.54 | 2.23 | 2.20 | 89% |
| 2012 | 78 | 7.4% | 2.03 | 3.24 | 2.2% | 3.34 | 2.06 | 2.50 | 92% |
| 2013 | 54 | 2.5% | 1.09 | 1.72 | 1.5% | 1.70 | 1.10 | 1.33 | 81% |
| 2014 | 55 | 4.8% | 1.78 | 3.01 | 1.5% | 3.11 | 1.80 | 2.27 | 85% |
| 2015 | 51 | 3.3% | 1.78 | 2.88 | 1.0% | 3.21 | 1.81 | 2.31 | 76% |
| 2016 | 37 | 3.8% | 1.92 | 3.08 | 1.5% | 2.56 | 1.94 | 1.96 | 86% |
| 2017 | 25 | 1.8% | 2.08 | 3.36 | 0.4% | 4.08 | 2.09 | 2.32 | 72% |
| **all** | **388** | **4.2%** | **1.74** | **2.79** | **2.2%** | **1.87** | **4.66** | **5.24** | **85%** |

### 2011-17, validation, MLE

| Year | Trades | Return | Sharpe | Sortino | Max DD | Calmar | t | HAC t | Win |
|---|---|---|---|---|---|---|---|---|---|
| 2011 | 103 | 6.8% | 3.11 | 5.35 | 0.8% | 8.18 | 3.15 | 3.46 | 86% |
| 2012 | 94 | 7.2% | 1.98 | 3.10 | 2.2% | 3.25 | 2.01 | 2.40 | 90% |
| 2013 | 57 | 2.8% | 1.25 | 2.04 | 1.1% | 2.61 | 1.27 | 1.67 | 81% |
| 2014 | 72 | 5.6% | 2.07 | 3.52 | 1.2% | 4.55 | 2.10 | 2.70 | 83% |
| 2015 | 60 | 4.0% | 2.01 | 3.44 | 1.3% | 3.12 | 2.04 | 2.47 | 85% |
| 2016 | 53 | 2.7% | 1.23 | 1.82 | 2.0% | 1.38 | 1.24 | 1.27 | 79% |
| 2017 | 33 | 1.9% | 2.17 | 3.49 | 0.8% | 2.32 | 2.19 | 2.06 | 70% |
| **all** | **472** | **4.4%** | **1.85** | **2.98** | **2.2%** | **1.99** | **4.96** | **5.62** | **84%** |

### 2000-10, selection, MCMC

| Year | Trades | Return | Sharpe | Sortino | Max DD | Calmar | t | HAC t | Win |
|---|---|---|---|---|---|---|---|---|---|
| 2000 | 13 | 0.5% | 1.31 | 2.07 | 0.2% | 3.44 | 1.17 | 2.83 | 92% |
| 2001 | 78 | 7.1% | 2.45 | 6.09 | 0.6% | 12.54 | 2.44 | 3.17 | 90% |
| 2002 | 96 | 5.9% | 2.33 | 3.88 | 0.8% | 7.54 | 2.33 | 3.02 | 89% |
| 2003 | 101 | 4.8% | 1.84 | 2.83 | 1.5% | 3.15 | 1.84 | 1.84 | 82% |
| 2004 | 72 | 4.5% | 1.31 | 2.04 | 2.2% | 2.02 | 1.31 | 1.35 | 81% |
| 2005 | 59 | 4.0% | 2.05 | 3.55 | 1.1% | 3.67 | 2.06 | 2.55 | 81% |
| 2006 | 71 | 7.0% | 3.34 | 5.75 | 0.7% | 9.87 | 3.37 | 5.02 | 89% |
| 2007 | 95 | 3.7% | 1.31 | 2.03 | 1.9% | 1.97 | 1.32 | 2.28 | 77% |
| 2008 | 107 | 10.2% | 3.21 | 5.96 | 1.0% | 10.12 | 3.26 | 2.95 | 89% |
| 2009 | 79 | 9.0% | 4.00 | 6.73 | 0.7% | 13.27 | 4.04 | 5.69 | 94% |
| 2010 | 34 | 3.9% | 2.32 | 4.55 | 0.7% | 5.91 | 2.34 | 2.95 | 94% |
| **all** | **805** | **5.6%** | **2.24** | **3.84** | **2.2%** | **2.51** | **7.39** | **8.12** | **86%** |

### 2000-10, selection, MLE

| Year | Trades | Return | Sharpe | Sortino | Max DD | Calmar | t | HAC t | Win |
|---|---|---|---|---|---|---|---|---|---|
| 2000 | 16 | 0.5% | 1.05 | 1.57 | 0.2% | 2.44 | 0.94 | 2.73 | 88% |
| 2001 | 76 | 5.8% | 2.62 | 5.54 | 0.5% | 10.66 | 2.61 | 4.17 | 92% |
| 2002 | 102 | 6.1% | 2.51 | 4.22 | 0.8% | 7.67 | 2.51 | 3.49 | 87% |
| 2003 | 117 | 5.2% | 1.94 | 2.94 | 1.6% | 3.33 | 1.94 | 1.95 | 83% |
| 2004 | 74 | 3.9% | 1.08 | 1.63 | 2.7% | 1.43 | 1.08 | 1.07 | 82% |
| 2005 | 76 | 4.5% | 2.12 | 3.65 | 0.9% | 4.76 | 2.13 | 2.45 | 79% |
| 2006 | 90 | 5.0% | 2.17 | 3.40 | 0.9% | 5.66 | 2.19 | 3.29 | 83% |
| 2007 | 110 | 3.8% | 1.32 | 2.08 | 1.6% | 2.41 | 1.34 | 2.21 | 75% |
| 2008 | 114 | 8.4% | 2.87 | 5.08 | 1.2% | 7.20 | 2.91 | 2.90 | 85% |
| 2009 | 96 | 7.9% | 3.12 | 5.31 | 1.6% | 4.90 | 3.16 | 4.67 | 92% |
| 2010 | 46 | 3.9% | 2.25 | 4.28 | 0.6% | 6.15 | 2.27 | 2.60 | 89% |
| **all** | **917** | **5.1%** | **2.04** | **3.34** | **2.7%** | **1.87** | **6.74** | **7.67** | **85%** |
