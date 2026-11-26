
  SELECT *, CASE
      WHEN date <= '2013-12-31' THEN '1: 2007-2013'
      WHEN date <= '2019-12-31' THEN '2: 2014-2019'
      WHEN date <= '2021-12-31' THEN '3: 2020-2021'
      WHEN date <= '2025-12-31' THEN '4: 2022-2025'
      ELSE '5: 2026 YTD' END AS regime
  FROM daily
), edges AS (
  SELECT regime,
         MIN(date) AS first_day, MAX(date) AS last_day,
         MIN(brent) AS brent_min, MAX(brent) AS brent_max, AVG(brent) AS brent_avg,
         AVG(usdinr) AS usdinr_avg
  FROM reg GROUP BY regime
)
SELECT e.regime, e.first_day, e.last_day,
       ROUND(e.brent_min,1) AS brent_min, ROUND(e.brent_max,1) AS brent_max, ROUND(e.brent_avg,1) AS brent_avg,
       ROUND(e.usdinr_avg,2) AS usdinr_avg,
       ROUND(((SELECT nifty FROM daily WHERE date = e.last_day) / (SELECT nifty FROM daily WHERE date = e.first_day) - 1) * 100, 1) AS nifty_change_pct
FROM edges e ORDER BY e.regime;

-- Q2. Weekly Friday-close log returns (Brent, NIFTY, USD/INR) ---------------------------------------
-- week key = the Friday ending the week; the last trading day in each week supplies the close.
CREATE TEMP VIEW weekly_close AS
WITH k AS (
  SELECT date, nifty, brent, usdinr,
         date(date, '+' || ((5 - CAST(strftime('%w', date) AS INTEGER) + 7) % 7) || ' days') AS week_end
  FROM daily
), ranked AS (
  SELECT *, ROW_NUMBER() OVER (PARTITION BY week_end ORDER BY date DESC) AS rn FROM k
)
SELECT week_end, nifty, brent, usdinr FROM ranked WHERE rn = 1;

CREATE TEMP VIEW weekly_ret AS
SELECT week_end,
       100 * LN(nifty  / LAG(nifty)  OVER (ORDER BY week_end)) AS r_nifty,
       100 * LN(brent  / LAG(brent)  OVER (ORDER BY week_end)) AS r_brent,
       100 * LN(usdinr / LAG(usdinr) OVER (ORDER BY week_end)) AS r_usdinr
FROM weekly_close;

-- Q3. Correlation of weekly Brent and NIFTY returns by regime (SQLite has no CORR) ------------------
SELECT CASE
         WHEN week_end <= '2013-12-31' THEN '2007-2013' WHEN week_end <= '2019-12-31' THEN '2014-2019'
         WHEN week_end <= '2021-12-31' THEN '2020-2021' WHEN week_end <= '2025-12-31' THEN '2022-2025'
         ELSE '2026 YTD' END AS regime,
       COUNT(*) AS weeks,
       ROUND((AVG(r_brent * r_nifty) - AVG(r_brent) * AVG(r_nifty)) /
             (SQRT(AVG(r_brent * r_brent) - AVG(r_brent) * AVG(r_brent)) *
              SQRT(AVG(r_nifty * r_nifty) - AVG(r_nifty) * AVG(r_nifty))), 3) AS corr_brent_nifty
FROM weekly_ret WHERE r_nifty IS NOT NULL AND r_brent IS NOT NULL
GROUP BY 1 ORDER BY 1;

-- Q4. Detect oil-shock events: 20-trading-day Brent log change beyond +/-20%, one event per episode --
-- An event is a crossing day with no same-direction crossing in the previous 40 trading days.
CREATE TEMP VIEW brent_signal AS
WITH l AS (
  SELECT date, price, LN(price / LAG(price, 20) OVER (ORDER BY date)) AS l20 FROM brent_full
), f AS (
  SELECT date, price, l20,
         CASE WHEN l20 >=  0.20 THEN 1 ELSE 0 END AS up,
         CASE WHEN l20 <= -0.20 THEN 1 ELSE 0 END AS dn
  FROM l WHERE l20 IS NOT NULL
)
SELECT date, price, l20, up, dn,
       COALESCE(SUM(up) OVER (ORDER BY date ROWS BETWEEN 40 PRECEDING AND 1 PRECEDING), 0) AS up_prev40,
       COALESCE(SUM(dn) OVER (ORDER BY date ROWS BETWEEN 40 PRECEDING AND 1 PRECEDING), 0) AS dn_prev40
FROM f;

CREATE TEMP VIEW shock_events AS
SELECT date AS event_date,
       CASE WHEN up = 1 THEN 'Oil UP' ELSE 'Oil DOWN' END AS direction,
       ROUND((EXP(l20) - 1) * 100, 1) AS brent_20d_pct, price AS brent_price
FROM brent_signal
WHERE date >= '2007-10-01'
  AND ((up = 1 AND up_prev40 = 0) OR (dn = 1 AND dn_prev40 = 0));

SELECT * FROM shock_events ORDER BY event_date;

-- Q5. Event study: NIFTY return before and after each shock (trading-day windows) -------------------
WITH n AS (SELECT date, nifty, ROW_NUMBER() OVER (ORDER BY date) AS pos FROM daily),
ev AS (
  SELECT s.event_date, s.direction, s.brent_20d_pct,
         (SELECT MIN(pos) FROM n WHERE n.date >= s.event_date) AS p0
  FROM shock_events s
)
SELECT ev.event_date, ev.direction, ev.brent_20d_pct,
       ROUND(100 * LN(a.nifty / b.nifty), 1) AS nifty_pre20,
       ROUND(100 * LN(c.nifty / a.nifty), 1) AS nifty_post20
FROM ev
JOIN n a ON a.pos = ev.p0
JOIN n b ON b.pos = ev.p0 - 20
LEFT JOIN n c ON c.pos = ev.p0 + 20
ORDER BY ev.event_date;

-- Q6. Brent in rupee terms (the import-bill view) --------------------------------------------------------
SELECT strftime('%Y', date) AS yr,
       ROUND(AVG(brent), 1) AS brent_usd, ROUND(AVG(usdinr), 2) AS usdinr,
       ROUND(AVG(brent * usdinr), 0) AS brent_inr_per_bbl,
       ROUND(MAX(brent * usdinr), 0) AS peak_inr_per_bbl
FROM daily GROUP BY yr ORDER BY yr;

-- Q7. Sector scorecard for the 2026 shock month (27-Feb to 30-Mar-2026; 31-Mar was an NSE holiday so the last trading day on or before is used) ----
WITH pick AS (
  SELECT (SELECT MAX(date) FROM daily WHERE date <= '2026-02-27') AS d0,
         (SELECT MAX(date) FROM daily WHERE date <= '2026-03-31') AS d1
)
SELECT 'NIFTY 50' AS series, ROUND((b.nifty / a.nifty - 1) * 100, 1) AS ret_pct FROM pick p, daily a, daily b WHERE a.date = p.d0 AND b.date = p.d1
UNION ALL SELECT 'PSU Banks', ROUND((b.psu_banks / a.psu_banks - 1) * 100, 1) FROM pick p, daily a, daily b WHERE a.date = p.d0 AND b.date = p.d1
UNION ALL SELECT 'Banks', ROUND((b.banks / a.banks - 1) * 100, 1) FROM pick p, daily a, daily b WHERE a.date = p.d0 AND b.date = p.d1
UNION ALL SELECT 'Energy & PSU (CPSE)', ROUND((b.cpse / a.cpse - 1) * 100, 1) FROM pick p, daily a, daily b WHERE a.date = p.d0 AND b.date = p.d1
UNION ALL SELECT 'Auto & Transport', ROUND((b.auto_transport / a.auto_transport - 1) * 100, 1) FROM pick p, daily a, daily b WHERE a.date = p.d0 AND b.date = p.d1
UNION ALL SELECT 'FMCG', ROUND((b.fmcg / a.fmcg - 1) * 100, 1) FROM pick p, daily a, daily b WHERE a.date = p.d0 AND b.date = p.d1
UNION ALL SELECT 'Pharma', ROUND((b.pharma / a.pharma - 1) * 100, 1) FROM pick p, daily a, daily b WHERE a.date = p.d0 AND b.date = p.d1
UNION ALL SELECT 'IT', ROUND((b.it / a.it - 1) * 100, 1) FROM pick p, daily a, daily b WHERE a.date = p.d0 AND b.date = p.d1;
