#!/usr/bin/env bash
# Optional local copy of the Medicaid files (~4 GB) for offline work. `just ingest` doesn't need it:
# ClickHouse reads them from download.medicaid.gov directly.
set -euo pipefail
cd "$(dirname "$0")/../data" && mkdir -p medicaid && cd medicaid
B=https://download.medicaid.gov/data
xargs -P 6 -n 1 curl -fsSLO <<URLS
$B/StateDrugUtilizationData-2018.csv
$B/StateDrugUtilizationData-2019.csv
$B/sdud2020_updatedJuly2026.csv
$B/sdud2021_updatedJuly2026.csv
$B/sdud2022_updatedJuly2026.csv
$B/sdud2023_updatedJuly2026.csv
$B/sdud2024_updatedJuly2026.csv
$B/sdud2025_updatedjuly2026.csv
$B/sdud2026_updated11242026.csv
$B/nadac-national-average-drug-acquisition-cost-12-02-2026.csv
URLS
ls -lh
