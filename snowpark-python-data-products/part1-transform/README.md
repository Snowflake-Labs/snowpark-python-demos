# Part 1: Transform

Companion files for **"I'm Not a Python Expert. I Built a Data Product with Python Anyway. Part 1: Transform."**

The post follows Priya, a SQL-focused measurement analyst at a fictional media company. She builds one campaign performance table with one definition of a conversion. She never writes Python: Cortex Code writes, runs, fixes and deploys it from her prompts.

**You don't need anything in this folder to follow the post.** It's here so you can see what the prompts produced, and reproduce the results if you want to.

## What's here

| File | What it is | Post step |
| --- | --- | --- |
| `prompts.md` | The six prompts Priya typed. They're the only input. | All |
| `sql/01_sample_data.sql` | Fictional impressions, clicks and conversions, plus the C-GOLD test campaign and its expected answers | 1, 2 |
| `first_attempt.py` | Cortex Code's first version. It fails with `invalid identifier 'UTC'`, and after that fix it fails the test. | 4, 5 |
| `sql/02_golden_test.sql` | Compares the C-GOLD output with the hand-computed answers | 5 |
| `build_campaign_performance.py` | The version that passed the test | 6 |
| `deploy.py` | Deploys it as the `BUILD_CAMPAIGN_PERFORMANCE` stored procedure and runs it once | 7 |
| `sql/03_checks.sql` | Impression uniqueness check and the plain-SQL reconciliation at report grain | 8 |

## Reproduce the results (optional)

You need a role that can create a schema, tables, a stage and a procedure, and a default connection in `~/.snowflake/connections.toml`.

1. Run `sql/01_sample_data.sql` in a Snowsight worksheet. It creates `ADS_DEV.MEASUREMENT`; uncomment the `CREATE DATABASE` line if you need it, or change the schema name everywhere.
2. `pip install snowflake-snowpark-python`, then `python deploy.py`. You'll see output like this:
   ```
   Procedure created.
     execute as: OWNER
     runtime_version: 3.11
   Wrote 533 rows. Dropped 62 conversion rows with no ORDER_ID and 29 with no CONVERSION_TS.
   ```
3. Run `sql/02_golden_test.sql`. All five rows should say `ok`. The C-GOLD rows are written by hand, so this result is the same on every run.
4. Run `sql/03_checks.sql`. Expect 0 duplicate impressions and 0 mismatched rows, with the same totals on both sides.

The bulk sample data is generated with Snowflake's random functions, so your volumes will be close to the post's (about 7,300 conversion rows and 5,900 conversions) but not identical. The checks hold either way.
