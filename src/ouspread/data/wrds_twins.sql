-- Twin share classes and same-index ETF pairs (DECISIONS 2026-10-25). Same format as wrds_equity.sql: data/equity.py fills {start}/{end}.
-- A twin = two common-share permnos (shrcd 10/11) of the same company (permco) trading at the same time; ETF twins hold the same index or metal.

-- name: twin_names
SELECT DISTINCT n.permno, n.permco, n.ticker, n.comnam, n.shrcls, n.shrcd, n.exchcd, n.namedt, n.nameendt
FROM crsp.dsenames n
WHERE n.shrcd IN (10, 11) AND n.nameendt >= '{start}' AND n.namedt <= '{end}'
  AND n.permco IN (SELECT permco FROM crsp.dsenames WHERE shrcd IN (10, 11) AND nameendt >= '{start}' AND namedt <= '{end}'
                   GROUP BY permco HAVING COUNT(DISTINCT permno) >= 2);

-- name: twin_daily
SELECT d.permno, d.date, d.prc, d.ret, d.retx, d.vol, d.shrout, d.bid, d.ask, d.cfacpr
FROM crsp.dsf d
WHERE d.date BETWEEN '{start}' AND '{end}'
  AND d.permno IN (SELECT permno FROM crsp.dsenames WHERE shrcd IN (10, 11) AND nameendt >= '{start}' AND namedt <= '{end}'
                   AND permco IN (SELECT permco FROM crsp.dsenames WHERE shrcd IN (10, 11) AND nameendt >= '{start}' AND namedt <= '{end}'
                                  GROUP BY permco HAVING COUNT(DISTINCT permno) >= 2));

-- name: etf_twins_daily
SELECT d.permno, d.date, d.prc, d.ret, d.retx, d.vol, d.shrout, d.bid, d.ask, d.cfacpr, n.ticker
FROM crsp.dsf d JOIN crsp.dsenames n ON n.permno = d.permno AND d.date BETWEEN n.namedt AND n.nameendt
WHERE d.date BETWEEN '{start}' AND '{end}' AND n.shrcd = 73
  AND n.ticker IN ('SPY', 'IVV', 'VOO', 'QQQ', 'IWM', 'VTWO', 'GLD', 'IAU', 'SGOL', 'SLV', 'SIVR', 'EFA', 'IEFA', 'EEM', 'IEMG',
                   'TLT', 'VGLT', 'SPTL', 'AGG', 'BND', 'LQD', 'VCLT', 'HYG', 'JNK');
