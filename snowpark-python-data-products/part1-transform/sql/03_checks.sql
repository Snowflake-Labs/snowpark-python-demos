-- Part 1 (Transform), Step 8: checks Priya ran in SQL after deploying the procedure.

-- Check 2: impression ids must be unique, or every join inflates the counts. Expect 0.
SELECT COUNT(*) - COUNT(DISTINCT impression_id) AS duplicate_impressions
FROM ADS_DEV.MEASUREMENT.RAW_IMPRESSIONS;

-- Check 3: the same rule written in plain SQL, compared with the table at the report grain.
-- Expect mismatched_rows = 0 and matching totals.
WITH convs AS (
  SELECT order_id, user_id, revenue,
         CONVERT_TIMEZONE('UTC', conversion_ts)::TIMESTAMP_NTZ AS conv_utc
  FROM ADS_DEV.MEASUREMENT.RAW_CONVERSIONS
  WHERE order_id IS NOT NULL AND conversion_ts IS NOT NULL
  QUALIFY ROW_NUMBER() OVER (PARTITION BY order_id
          ORDER BY IFF(source_system = 'web', 0, 1), conversion_ts, conversion_id) = 1
),
imps AS (
  SELECT impression_id, campaign_id, audience_id, user_id,
         CONVERT_TIMEZONE('America/Los_Angeles', 'UTC', impression_ts) AS imp_utc
  FROM ADS_DEV.MEASUREMENT.RAW_IMPRESSIONS
),
attributed AS (
  SELECT c.order_id, c.revenue, TO_DATE(i.imp_utc) AS report_date, i.campaign_id, i.audience_id
  FROM convs c
  JOIN imps i
    ON i.user_id = c.user_id
   AND i.imp_utc <= c.conv_utc
   AND i.imp_utc >= DATEADD('day', -7, c.conv_utc)
  QUALIFY ROW_NUMBER() OVER (PARTITION BY c.order_id ORDER BY i.imp_utc DESC, i.impression_id) = 1
),
sql_daily AS (
  SELECT report_date, campaign_id, audience_id, COUNT(*) AS conversions, SUM(revenue) AS revenue
  FROM attributed GROUP BY 1, 2, 3
),
table_daily AS (
  SELECT report_date, campaign_id, audience_id, conversions, revenue
  FROM ADS_DEV.MEASUREMENT.CAMPAIGN_PERFORMANCE_DAILY WHERE conversions > 0
)
SELECT COUNT(*) AS rows_compared,
       COUNT_IF(NOT (EQUAL_NULL(s.conversions, t.conversions)
                AND EQUAL_NULL(s.revenue, t.revenue))) AS mismatched_rows,
       SUM(t.conversions) AS table_conversions, SUM(s.conversions) AS sql_conversions,
       SUM(t.revenue) AS table_revenue, SUM(s.revenue) AS sql_revenue
FROM sql_daily s
FULL OUTER JOIN table_daily t
  ON s.report_date = t.report_date AND s.campaign_id = t.campaign_id AND s.audience_id = t.audience_id;
