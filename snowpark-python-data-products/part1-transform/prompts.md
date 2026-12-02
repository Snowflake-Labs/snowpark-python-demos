# Part 1 prompts

The six prompts Priya gave Cortex Code in Part 1. They are the only input she typed. Everything else in this folder is what Cortex Code produced from them.

## Prompt 1: profile the data

```
I own a measurement data product in the schema ADS_DEV.MEASUREMENT.
I have three raw tables: RAW_IMPRESSIONS, RAW_CLICKS and RAW_CONVERSIONS.
Look at their columns, data types and row counts, and tell me what you see.
Don't write any code yet.
```

## Prompt 2: write down the right answers first

```
In ADS_DEV.MEASUREMENT, add a test campaign C-GOLD to the raw tables with these cases:
G1: one order reported by web ($50.00) and by the partner feed ($51.50).
G2: an ad at 8pm Pacific on Nov 17, purchase ($80) at 2am UTC on Nov 25.
G3: an ad to audience A-GOLD-1 on Nov 20 and to A-GOLD-2 on Nov 21, purchase ($30) on Nov 22.
G4: an ad on Nov 10, purchase ($99) on Nov 20.
G5: a purchase ($40) with no order id.
G6: a purchase ($25) with no timestamp.
G7: an ad at 10am Pacific on Nov 23, purchase ($45) one hour later.
Add one click on the G1 ad. Then create GOLDEN_EXPECTED with the answers below.
```

Result: the C-GOLD section of `sql/01_sample_data.sql`.

## Prompt 3: state the business rules

```
Build a Snowpark Python pipeline that writes ADS_DEV.MEASUREMENT.CAMPAIGN_PERFORMANCE_DAILY
with one row per report_date, campaign_id and audience_id.

Rules:
- A conversion is one ORDER_ID. If an order appears more than once, keep the 'web'
  record, then the earliest CONVERSION_TS, then the lowest CONVERSION_ID.
- Drop rows with no ORDER_ID or no CONVERSION_TS, and report how many were dropped.
- Credit each conversion to the latest impression for the same USER_ID at or before
  the purchase, and no more than 7 days earlier.
- Impressions are logged in America/Los_Angeles. Compare everything in UTC.
  report_date is the UTC date of the impression.
- Refunds are not netted. This table counts gross purchases.
- conversion_rate = conversions / impressions.
- Use Snowpark DataFrames throughout. Don't call to_pandas() or collect rows to the client.
- Replace the table on each run, but keep the access the team already has on it.
```

Result: `first_attempt.py`.

## Prompt 4: paste the error back

```
The run failed with: invalid identifier 'UTC'. Fix it and tell me what you changed.
```

## Prompt 5: the test failed, so audit every rule

```
The C-GOLD test fails on G2. Explain why in plain English.
Then go through every rule in my build prompt, tell me which ones the code doesn't
implement, and fix all of them. Re-run the pipeline when you're done.
```

Result: `build_campaign_performance.py`.

## Prompt 6: deploy it

```
Deploy this as a stored procedure BUILD_CAMPAIGN_PERFORMANCE in ADS_DEV.MEASUREMENT
that I can call from SQL. Tell me which role it executes as, and run it once.
```

Result: `deploy.py`.
