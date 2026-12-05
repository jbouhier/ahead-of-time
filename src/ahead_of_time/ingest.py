"""Load Medicaid drug data into ClickHouse and build quarterly series.

ClickHouse pulls the CSVs straight from download.medicaid.gov with url(): nothing is uploaded
from this machine. Sources (public, no key):
- State Drug Utilization Data (SDUD): prescriptions and spend per state x drug x quarter.
- NADAC: weekly national average acquisition cost per drug package (NDC), latest file only.

Run: `just ingest`. File names change when CMS republishes; update the lists below.
"""

from .db import client, init_schema

BASE = "https://download.medicaid.gov/data/"
SDUD_FILES = [
    "StateDrugUtilizationData-2018.csv",
    "StateDrugUtilizationData-2019.csv",
    "sdud2020_updatedJuly2026.csv",
    "sdud2021_updatedJuly2026.csv",
    "sdud2022_updatedJuly2026.csv",
    "sdud2023_updatedJuly2026.csv",
    "sdud2024_updatedJuly2026.csv",
    "sdud2025_updatedjuly2026.csv",
    "sdud2026_updated11242026.csv",
]
NADAC_FILE = "nadac-national-average-drug-acquisition-cost-12-02-2026.csv"

SDUD_COLS = (
    "utilization_type LowCardinality(String), state LowCardinality(String), ndc String, labeler_code String, "
    "product_code String, package_size String, year UInt16, quarter UInt8, "
    "suppression_used LowCardinality(String), product_name String, units_reimbursed Nullable(Float64), "
    "number_of_prescriptions Nullable(Float64), total_amount_reimbursed Nullable(Float64), "
    "medicaid_amount_reimbursed Nullable(Float64), non_medicaid_amount_reimbursed Nullable(Float64)"
)
NADAC_COLS = (
    "ndc_description String, ndc String, nadac_per_unit Float64, effective_date String, "
    "pricing_unit LowCardinality(String), pharmacy_type_indicator LowCardinality(String), "
    "otc LowCardinality(String), explanation_code String, classification_for_rate_setting LowCardinality(String), "
    "generic_nadac_per_unit Nullable(Float64), generic_effective_date String, as_of_date String"
)

TABLES = [
    f"CREATE TABLE IF NOT EXISTS sdud ({SDUD_COLS}) ENGINE = MergeTree ORDER BY (state, product_name, year, quarter)",
    f"CREATE TABLE IF NOT EXISTS nadac ({NADAC_COLS}) ENGINE = MergeTree ORDER BY (ndc, as_of_date)",
]

CSV_SETTINGS = {"input_format_csv_skip_first_lines": 1, "input_format_csv_empty_as_default": 1}

# One series per state x drug: quarterly prescriptions. Keeps only drugs with a full history and
# drops quarters that too few states have reported yet (latest quarter fills in over months).
# Product names are truncated to 10 chars by CMS; upper(trim()) merges case variants.
BUILD_SERIES = """
INSERT INTO series
WITH q AS (
    SELECT year, quarter FROM sdud WHERE state != 'XX'
    GROUP BY year, quarter HAVING uniqExact(state) >= 45
),
agg AS (
    SELECT state, upper(trim(product_name)) AS drug, makeDate(year, (quarter - 1) * 3 + 1, 1) AS d,
           sum(number_of_prescriptions) AS rx
    FROM sdud
    WHERE state != 'XX' AND (year, quarter) IN (SELECT year, quarter FROM q)
      AND number_of_prescriptions IS NOT NULL
    GROUP BY state, drug, d
)
SELECT concat('rx:', state, ':', drug), toDateTime(d), rx
FROM agg
WHERE (state, drug) IN (
    SELECT state, drug FROM agg GROUP BY state, drug
    HAVING count() = (SELECT count() FROM q) AND min(rx) >= 100
)
"""


def load_url(table: str, file: str, cols: str) -> None:
    print(f"{table:5} <- {file}", flush=True)
    client().command(
        f"INSERT INTO {table} SELECT * FROM url('{BASE}{file}', 'CSV', '{cols}')",
        settings=CSV_SETTINGS,
    )


def main() -> None:
    init_schema()
    c = client()
    for ddl in TABLES:
        c.command(ddl)
    c.command("TRUNCATE TABLE sdud")
    c.command("TRUNCATE TABLE nadac")
    for f in SDUD_FILES:
        load_url("sdud", f, SDUD_COLS)
    load_url("nadac", NADAC_FILE, NADAC_COLS)
    c.command("DELETE FROM series WHERE startsWith(series_id, 'rx:')")
    c.command(BUILD_SERIES)
    n, rows = c.query("SELECT uniqExact(series_id), count() FROM series WHERE startsWith(series_id, 'rx:')").first_row
    print(f"series: {n} (rx:<state>:<drug>), {rows} rows")


if __name__ == "__main__":
    main()
