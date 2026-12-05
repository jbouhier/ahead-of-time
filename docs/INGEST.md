# Ingest runbook (Saturday)

## 0. Our data: Medicaid (public, no key)

```bash
just ingest   # ClickHouse reads the CSVs from download.medicaid.gov (url()), nothing uploaded
              # → tables sdud, nadac + series rx:<state>:<drug> (quarterly prescriptions)
```
Files (minimal set, listed in `src/ahead_of_time/ingest.py`): SDUD 2018–2026 + latest NADAC.
Sources: https://data.medicaid.gov — *State Drug Utilization Data* and *NADAC*. File names change
when CMS republishes; update the lists. `just data` keeps an optional local copy.
`state = 'XX'` is the national total (excluded from series). Recent quarters fill in over months,
so `ingest` keeps only quarters reported by ≥45 states.

Service: **Hackathon** · ClickHouse Cloud · AWS eu-central-1
`SVC=08d4c165-d197-47ca-b50e-074cf2c9ac08`

Auth: `clickhousectl` reads `CLICKHOUSE_CLOUD_API_KEY/SECRET` from `.env` automatically —
**run it from the project root**. Check with `clickhousectl cloud auth whoami`.
Never pass secrets as flags; keep them in `.env` and reference `"$VAR"` after `set -a; source .env; set +a`.

## 1. Data in a bucket (S3 / GCS / Azure) → ClickPipe

```bash
SVC=08d4c165-d197-47ca-b50e-074cf2c9ac08
URL='https://<bucket>.s3.<region>.amazonaws.com/path/*.parquet'   # public bucket: --auth public

# discover schema first
clickhousectl cloud clickpipe schema-discover object-storage $SVC \
  --storage-type s3 --source-url "$URL" --format Parquet --auth public --json > /tmp/disc.json

# create the pipe (add --continuous to keep ingesting new files)
clickhousectl cloud clickpipe create object-storage $SVC \
  --name raw-data --storage-type s3 --source-url "$URL" --format Parquet --auth public \
  --database default --table raw_data --columns-from /tmp/disc.json

clickhousectl cloud clickpipe list $SVC
clickhousectl cloud clickpipe get  $SVC <clickpipe-id>
```
Private S3: `--access-key-id "$AWS_ACCESS_KEY_ID" --secret-key "$AWS_SECRET_ACCESS_KEY"` (or `--iam-role`).
GCS: `--storage-type gcs`. Check `clickhousectl cloud clickpipe create object-storage --help` for exact `--auth` values.

## 2. Data at a plain URL (open-data CSV/Parquet) → SQL, no ClickPipe

ClickPipes can't read arbitrary HTTP URLs; ClickHouse can, directly:
```bash
clickhousectl cloud clickhouse query $SVC --query "
  CREATE TABLE raw_data ENGINE = MergeTree ORDER BY tuple() AS
  SELECT * FROM url('https://…/file.csv', 'CSVWithNames')"
```

## 3. Data from Postgres / MySQL / Kafka

`clickhousectl cloud clickpipe create postgres|mysql|kafka --help` — CDC or streaming.

## 4. Shape it for the forecaster

The app reads `series(series_id, ts, value)`:
```sql
INSERT INTO series
SELECT '<series name>', toStartOfHour(<ts_col>), avg(<value_col>)
FROM raw_data GROUP BY 1, 2;
```
Then enter the `series_id` in the dashboard sidebar.
