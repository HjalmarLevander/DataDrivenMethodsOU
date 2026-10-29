-- Equity-residual dataset: S&P 500 stocks against their SPDR sector ETFs, point in time.  WRDS PostgreSQL (wrds-pgdata).
-- Legacy CRSP (SIZ) tables; they cover data through 2024. If WRDS has retired them for your account, the CIZ equivalents are
-- crsp.dsf_v2 / crsp.stksecurityinfohist / crsp.dsp500list_v2 (column names differ) -- check before running.
-- {start} / {end} are filled by data/equity.py. Each "-- name:" block is one query, saved as one parquet file.

-- name: sp500_members
-- Index membership history: one row per spell. A stock is in the universe on date t only if member_from <= t <= member_to.
SELECT permno, start AS member_from, ending AS member_to
FROM crsp.dsp500list
WHERE ending >= '{start}' AND start <= '{end}';

-- name: sector_etfs
-- The SPDR sector ETFs (and SPY as the market hedge). Tickers get reused over the decades, so also require share code 73 (ETF)
-- and the fund family's name.
SELECT DISTINCT permno, ticker, comnam, namedt, nameendt, shrcd, exchcd
FROM crsp.dsenames
WHERE ticker IN ('XLB', 'XLC', 'XLE', 'XLF', 'XLI', 'XLK', 'XLP', 'XLRE', 'XLU', 'XLV', 'XLY', 'SPY')
  AND shrcd = 73
  AND (comnam ILIKE '%SELECT SECTOR%' OR comnam ILIKE '%SPDR%');

-- name: gics_history
-- Point-in-time GICS sector for every member, so each stock is hedged with the ETF of the sector it was in AT THE TIME
-- (e.g. the 2018 move of Alphabet/Meta from tech to communication services). Linked CRSP<->Compustat through CCM.
SELECT l.lpermno AS permno, h.gvkey, h.gsector, h.ggroup, h.indfrom, h.indthru, l.linkdt, l.linkenddt
FROM comp.co_hgic h
JOIN crsp.ccmxpf_lnkhist l ON l.gvkey = h.gvkey
WHERE l.linktype IN ('LU', 'LC') AND l.linkprim IN ('P', 'C')
  AND l.lpermno IN (SELECT permno FROM crsp.dsp500list WHERE ending >= '{start}' AND start <= '{end}');

-- name: daily
-- Daily prices and returns for every stock that was ever a member in the window, plus the ETFs. Closing bid/ask for costs,
-- cfacpr to undo splits. ~1,100 stocks + 12 ETFs x ~6,300 days: about 6-7 million rows.
SELECT d.permno, d.date, d.prc, d.ret, d.retx, d.vol, d.shrout, d.bid, d.ask, d.cfacpr
FROM crsp.dsf d
WHERE d.date BETWEEN '{start}' AND '{end}'
  AND (d.permno IN (SELECT permno FROM crsp.dsp500list WHERE ending >= '{start}' AND start <= '{end}')
       OR d.permno IN (SELECT permno FROM crsp.dsenames
                       WHERE ticker IN ('XLB', 'XLC', 'XLE', 'XLF', 'XLI', 'XLK', 'XLP', 'XLRE', 'XLU', 'XLV', 'XLY', 'SPY')
                         AND shrcd = 73 AND (comnam ILIKE '%SELECT SECTOR%' OR comnam ILIKE '%SPDR%')));

-- name: delistings
-- Delisting returns, so a stock that leaves the market is closed at its true final value (no survivorship bias).
SELECT permno, dlstdt, dlret, dlstcd
FROM crsp.dsedelist
WHERE dlstdt BETWEEN '{start}' AND '{end}'
  AND permno IN (SELECT permno FROM crsp.dsp500list WHERE ending >= '{start}' AND start <= '{end}');
