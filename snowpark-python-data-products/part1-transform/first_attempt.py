"""The first version Cortex Code produced in Part 1, kept to show the error in Step 4.

Don't use this file. Running it fails with:
    SQL compilation error: ... invalid identifier 'UTC'
because the time zone name is passed as text that Snowpark reads as a column name.
After that one-line fix it runs, but it still fails the C-GOLD test in Step 5: it treats
impression times as UTC and skips several rules from Prompt 3. See
build_campaign_performance.py for the version that passed.
"""
from snowflake.snowpark import Session, Window
import snowflake.snowpark.functions as F

SOURCE = "ADS_DEV.MEASUREMENT"


def build_campaign_performance(session: Session) -> str:
    imps = session.table(f"{SOURCE}.RAW_IMPRESSIONS")
    clicks = session.table(f"{SOURCE}.RAW_CLICKS")
    convs = session.table(f"{SOURCE}.RAW_CONVERSIONS")

    # One row per ORDER_ID, preferring the 'web' record
    dedupe_window = Window.partition_by("ORDER_ID").order_by(
        F.when(F.col("SOURCE_SYSTEM") == "web", 0).otherwise(1)
    )
    clean_convs = (
        convs.with_column("RN", F.row_number().over(dedupe_window))
        .filter(F.col("RN") == 1)
        .with_column("CONVERSION_TS_UTC", F.to_timestamp_ntz(F.convert_timezone("UTC", F.col("CONVERSION_TS"))))
        .drop("RN")
    )

    # Attribute each conversion to the latest impression in the prior 7 days
    joined = clean_convs.join(
        imps,
        (clean_convs["USER_ID"] == imps["USER_ID"])
        & (imps["IMPRESSION_TS"] <= clean_convs["CONVERSION_TS_UTC"])
        & (imps["IMPRESSION_TS"] >= F.dateadd("day", F.lit(-7), clean_convs["CONVERSION_TS_UTC"])),
    )
    attribution_window = Window.partition_by("ORDER_ID").order_by(F.col("IMPRESSION_TS").desc())
    attributed = (
        joined.with_column("RN", F.row_number().over(attribution_window))
        .filter(F.col("RN") == 1)
        .select("IMPRESSION_ID", "ORDER_ID", "REVENUE")
    )

    # Daily rollup by campaign and audience
    daily_imps = imps.group_by(
        F.to_date(F.col("IMPRESSION_TS")).alias("REPORT_DATE"), "CAMPAIGN_ID", "AUDIENCE_ID"
    ).agg(F.count("IMPRESSION_ID").alias("IMPRESSIONS"))

    daily_clicks = (
        clicks.join(imps, "IMPRESSION_ID")
        .group_by(F.to_date(F.col("IMPRESSION_TS")).alias("REPORT_DATE"), "CAMPAIGN_ID", "AUDIENCE_ID")
        .agg(F.count("CLICK_ID").alias("CLICKS"))
    )

    daily_convs = (
        attributed.join(imps, "IMPRESSION_ID")
        .group_by(F.to_date(F.col("IMPRESSION_TS")).alias("REPORT_DATE"), "CAMPAIGN_ID", "AUDIENCE_ID")
        .agg(
            F.count("ORDER_ID").alias("CONVERSIONS"),
            F.sum("REVENUE").alias("REVENUE"),
        )
    )

    keys = ["REPORT_DATE", "CAMPAIGN_ID", "AUDIENCE_ID"]
    result = (
        daily_imps.join(daily_clicks, keys, "left")
        .join(daily_convs, keys, "left")
        .select(
            *keys,
            "IMPRESSIONS",
            F.coalesce(F.col("CLICKS"), F.lit(0)).alias("CLICKS"),
            F.coalesce(F.col("CONVERSIONS"), F.lit(0)).alias("CONVERSIONS"),
            F.coalesce(F.col("REVENUE"), F.lit(0)).alias("REVENUE"),
        )
        .with_column("CONVERSION_RATE", F.col("CONVERSIONS") / F.col("IMPRESSIONS"))
    )

    result.write.mode("overwrite").save_as_table(f"{SOURCE}.CAMPAIGN_PERFORMANCE_DAILY")
    return f"Wrote {result.count()} rows"
