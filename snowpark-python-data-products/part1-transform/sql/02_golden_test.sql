-- Part 1 (Transform), Step 5: compare the C-GOLD rows in the output table with the hand-computed answers.
-- Every row should say 'ok'. A MISMATCH means the pipeline doesn't implement one of the rules.
SELECT COALESCE(e.report_date, a.report_date) AS report_date,
       COALESCE(e.audience_id, a.audience_id) AS audience_id,
       e.conversions AS expected_conv, a.conversions AS got_conv,
       e.revenue AS expected_rev, a.revenue AS got_rev,
       IFF(EQUAL_NULL(e.impressions, a.impressions) AND EQUAL_NULL(e.clicks, a.clicks)
           AND EQUAL_NULL(e.conversions, a.conversions) AND EQUAL_NULL(e.revenue, a.revenue),
           'ok', 'MISMATCH') AS status
FROM ADS_DEV.MEASUREMENT.GOLDEN_EXPECTED e
FULL OUTER JOIN (SELECT * FROM ADS_DEV.MEASUREMENT.CAMPAIGN_PERFORMANCE_DAILY
                 WHERE campaign_id = 'C-GOLD') a
  ON a.report_date = e.report_date AND a.audience_id = e.audience_id
ORDER BY 1, 2;
