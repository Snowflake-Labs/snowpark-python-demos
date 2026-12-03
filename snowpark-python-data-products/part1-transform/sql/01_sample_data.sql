-- Part 1 (Transform): fictional sample data, the C-GOLD test campaign and its expected answers.
-- All data is generated; no real advertisers, users or orders.
-- The bulk rows use random functions, so volumes vary slightly between runs.
-- The C-GOLD test rows at the end are written by hand and never change.

-- CREATE DATABASE IF NOT EXISTS ADS_DEV;
CREATE SCHEMA IF NOT EXISTS ADS_DEV.MEASUREMENT;

-- 500,000 impressions over 21 days, logged in Pacific time with no time zone
CREATE OR REPLACE TABLE ADS_DEV.MEASUREMENT.RAW_IMPRESSIONS (
  IMPRESSION_ID STRING, CAMPAIGN_ID STRING, AUDIENCE_ID STRING, USER_ID STRING, IMPRESSION_TS TIMESTAMP_NTZ
) AS
SELECT 'I' || LPAD(SEQ4()::STRING, 7, '0'),
       'C-' || (100 + UNIFORM(1, 4, RANDOM(11)))::STRING,
       'A-' || UNIFORM(1, 6, RANDOM(12))::STRING,
       'U' || LPAD(UNIFORM(1, 20000, RANDOM(13))::STRING, 5, '0'),
       DATEADD('second', UNIFORM(0, 21*86400, RANDOM(14)), '2026-11-10 00:00:00'::TIMESTAMP_NTZ)
FROM TABLE(GENERATOR(ROWCOUNT => 500000));

-- About 3% of impressions are clicked
CREATE OR REPLACE TABLE ADS_DEV.MEASUREMENT.RAW_CLICKS (CLICK_ID STRING, IMPRESSION_ID STRING, CLICK_TS TIMESTAMP_NTZ) AS
SELECT 'K' || LPAD(ROW_NUMBER() OVER (ORDER BY IMPRESSION_ID)::STRING, 7, '0'), IMPRESSION_ID,
       DATEADD('second', UNIFORM(5, 600, RANDOM(21)), IMPRESSION_TS)
FROM ADS_DEV.MEASUREMENT.RAW_IMPRESSIONS
WHERE UNIFORM(0::FLOAT, 1::FLOAT, RANDOM(22)) < 0.03;

-- Purchases stamped in three time zones; the partner feed re-reports 1 in 5 orders,
-- and a broken feed sends some rows with no order id
CREATE OR REPLACE TABLE ADS_DEV.MEASUREMENT.RAW_CONVERSIONS (
  CONVERSION_ID STRING, USER_ID STRING, ORDER_ID STRING, CONVERSION_TS TIMESTAMP_TZ, REVENUE NUMBER(10,2), SOURCE_SYSTEM STRING
) AS
WITH base AS (
  SELECT USER_ID,
         DATEADD('second', UNIFORM(600, 9*86400, RANDOM(31)), CONVERT_TIMEZONE('America/Los_Angeles', 'UTC', IMPRESSION_TS)) AS conv_utc,
         UNIFORM(1, 3, RANDOM(32)) AS zone_pick,
         ROUND(UNIFORM(15::FLOAT, 240::FLOAT, RANDOM(33)), 2) AS revenue,
         ROW_NUMBER() OVER (ORDER BY IMPRESSION_ID) AS rn
  FROM ADS_DEV.MEASUREMENT.RAW_IMPRESSIONS
  WHERE UNIFORM(0::FLOAT, 1::FLOAT, RANDOM(34)) < 0.012
),
web AS (
  SELECT 'V' || LPAD(rn::STRING, 7, '0') AS conversion_id, USER_ID, 'ORD-' || LPAD(rn::STRING, 6, '0') AS order_id,
         TO_TIMESTAMP_TZ(TO_CHAR(DATEADD('hour', DECODE(zone_pick, 1, -8, 2, 0, 3, 1), conv_utc), 'YYYY-MM-DD HH24:MI:SS')
                         || DECODE(zone_pick, 1, ' -08:00', 2, ' +00:00', 3, ' +01:00')) AS conversion_ts,
         revenue, 'web' AS source_system, rn
  FROM base
)
SELECT conversion_id, USER_ID, order_id, conversion_ts, revenue, source_system FROM web
UNION ALL
SELECT 'P' || SUBSTR(conversion_id, 2), USER_ID, order_id, DATEADD('minute', 3, conversion_ts), revenue + 1.50, 'partner_feed'
FROM web WHERE MOD(rn, 5) = 0
UNION ALL
SELECT 'X' || LPAD(rn::STRING, 7, '0'), USER_ID, NULL, conversion_ts, revenue, 'partner_feed'
FROM web WHERE MOD(rn, 97) = 0;

-- Some partner rows arrive with no timestamp
INSERT INTO ADS_DEV.MEASUREMENT.RAW_CONVERSIONS
SELECT 'N' || SUBSTR(CONVERSION_ID, 2), USER_ID, 'ORD-N' || SUBSTR(ORDER_ID, 5), NULL, REVENUE, 'partner_feed'
FROM ADS_DEV.MEASUREMENT.RAW_CONVERSIONS
WHERE SOURCE_SYSTEM = 'web' AND CONVERSION_ID LIKE 'V%' AND MOD(SUBSTR(CONVERSION_ID, 2)::INT, 211) = 0;

-- C-GOLD: a test campaign with seven cases and hand-computed answers (Prompt 2)
INSERT INTO ADS_DEV.MEASUREMENT.RAW_IMPRESSIONS VALUES
 ('GI1',  'C-GOLD', 'A-GOLD-1', 'G1', '2026-11-18 10:00:00'),
 ('GI2',  'C-GOLD', 'A-GOLD-1', 'G2', '2026-11-17 20:00:00'),
 ('GI3A', 'C-GOLD', 'A-GOLD-1', 'G3', '2026-11-20 09:00:00'),
 ('GI3B', 'C-GOLD', 'A-GOLD-2', 'G3', '2026-11-21 09:00:00'),
 ('GI4',  'C-GOLD', 'A-GOLD-2', 'G4', '2026-11-10 12:00:00'),
 ('GI5',  'C-GOLD', 'A-GOLD-2', 'G5', '2026-11-21 10:00:00'),
 ('GI6',  'C-GOLD', 'A-GOLD-2', 'G6', '2026-11-21 11:00:00'),
 ('GI7',  'C-GOLD', 'A-GOLD-1', 'G7', '2026-11-23 10:00:00');

INSERT INTO ADS_DEV.MEASUREMENT.RAW_CLICKS VALUES ('GK1', 'GI1', '2026-11-18 10:02:00');

INSERT INTO ADS_DEV.MEASUREMENT.RAW_CONVERSIONS
SELECT column1, column2, column3, TO_TIMESTAMP_TZ(column4), column5, column6 FROM VALUES
 ('GV1', 'G1', 'ORD-G1', '2026-11-19 09:00:00 -08:00', 50.00, 'web'),
 ('GP1', 'G1', 'ORD-G1', '2026-11-19 17:03:00 +00:00', 51.50, 'partner_feed'),
 ('GV2', 'G2', 'ORD-G2', '2026-11-25 02:00:00 +00:00', 80.00, 'web'),
 ('GV3', 'G3', 'ORD-G3', '2026-11-22 12:00:00 +01:00', 30.00, 'web'),
 ('GV4', 'G4', 'ORD-G4', '2026-11-20 12:00:00 -08:00', 99.00, 'web'),
 ('GV5', 'G5', NULL,     '2026-11-21 12:00:00 -08:00', 40.00, 'partner_feed'),
 ('GV6', 'G6', 'ORD-G6', NULL,                         25.00, 'web'),
 ('GV7', 'G7', 'ORD-G7', '2026-11-23 19:00:00 +00:00', 45.00, 'web');

CREATE OR REPLACE TABLE ADS_DEV.MEASUREMENT.GOLDEN_EXPECTED AS
SELECT column1::DATE AS report_date, column2 AS campaign_id, column3 AS audience_id,
       column4 AS impressions, column5 AS clicks, column6 AS conversions, column7::NUMBER(10,2) AS revenue,
       column8 AS why
FROM VALUES
 ('2026-11-10', 'C-GOLD', 'A-GOLD-2', 1, 0, 0,   0.00, 'G4: purchase 10 days after the ad, outside the 7-day window'),
 ('2026-11-18', 'C-GOLD', 'A-GOLD-1', 2, 1, 2, 130.00, 'G1: web + partner record = 1 order at the web price (50). G2: 8pm Pacific ad is Nov 18 UTC, purchase 6d22h later counts (80)'),
 ('2026-11-20', 'C-GOLD', 'A-GOLD-1', 1, 0, 0,   0.00, 'G3: earlier ad loses to the later one'),
 ('2026-11-21', 'C-GOLD', 'A-GOLD-2', 3, 0, 1,  30.00, 'G3: latest ad before purchase wins (30). G5: no order id, dropped. G6: no timestamp, dropped'),
 ('2026-11-23', 'C-GOLD', 'A-GOLD-1', 1, 0, 1,  45.00, 'G7: 10am Pacific ad, purchase one hour later (7pm UTC) counts (45)');
