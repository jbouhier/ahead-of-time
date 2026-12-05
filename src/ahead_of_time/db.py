"""ClickHouse access: client, schema and the few queries the app needs."""

from functools import cache

import clickhouse_connect
import pandas as pd

from .config import settings

SCHEMA = [
    # Raw observations. One row per (series_id, ts).
    """
    CREATE TABLE IF NOT EXISTS series (
        series_id LowCardinality(String),
        ts DateTime,
        value Float64
    ) ENGINE = MergeTree ORDER BY (series_id, ts)
    """,
    # Forecast runs: one row per (run, step) with key quantiles.
    """
    CREATE TABLE IF NOT EXISTS forecasts (
        run_id String,
        series_id LowCardinality(String),
        ts DateTime,
        q10 Float64, q50 Float64, q90 Float64,
        model LowCardinality(String) DEFAULT '',
        created_at DateTime DEFAULT now()
    ) ENGINE = MergeTree ORDER BY (series_id, run_id, ts)
    """,
    # Human-in-the-loop audit log: every proposed action and its verdict (rule #5).
    """
    CREATE TABLE IF NOT EXISTS decisions (
        action_id String,
        run_id String,
        action String,
        rationale String,
        status Enum8('proposed' = 1, 'approved' = 2, 'rejected' = 3, 'executed' = 4),
        decided_by String,
        payload String DEFAULT '{}',
        trace_url String DEFAULT '',
        updated_at DateTime64(3) DEFAULT now64(3)
    ) ENGINE = ReplacingMergeTree(updated_at) ORDER BY action_id
    """,
    # Held-out backtest per series (scripts/forecast_all.py): which series the median can be trusted on.
    """
    CREATE TABLE IF NOT EXISTS backtest (
        run_id String,
        series_id LowCardinality(String),
        mase Float64, mase_naive Float64, coverage_80 Float64,
        created_at DateTime DEFAULT now()
    ) ENGINE = MergeTree ORDER BY (series_id, run_id)
    """,
    # Migration for tables created before `model` existed: which Timestral size produced the run.
    "ALTER TABLE forecasts ADD COLUMN IF NOT EXISTS model LowCardinality(String) DEFAULT '' AFTER q90",
    # Langfuse trace that made the forecast, so realized actuals can be scored back onto it.
    "ALTER TABLE forecasts ADD COLUMN IF NOT EXISTS trace_id String DEFAULT '' AFTER model",
    # 'executed' = the (mock) executor ran an approved action. Adding an enum value is metadata only.
    "ALTER TABLE decisions MODIFY COLUMN status Enum8('proposed' = 1, 'approved' = 2, 'rejected' = 3, 'executed' = 4)",
]


@cache
def client():
    return clickhouse_connect.get_client(
        host=settings.ch_host,
        port=settings.ch_port,
        username=settings.ch_user,
        password=settings.ch_password,
        database=settings.ch_database,
        secure=settings.ch_secure,
        send_receive_timeout=600,  # ingest: server-side url() loads of ~450 MB CSVs
    )


def init_schema() -> None:
    for ddl in SCHEMA:
        client().command(ddl)


def load_series(series_id: str) -> pd.DataFrame:
    """Return a DataFrame [ts, value] for one series, ordered by time."""
    return client().query_df(
        "SELECT ts, value FROM series WHERE series_id = {sid:String} ORDER BY ts",
        parameters={"sid": series_id},
    )


def list_series() -> list[str]:
    return [r[0] for r in client().query("SELECT DISTINCT series_id FROM series ORDER BY 1").result_rows]


def _utc(index) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(index)
    return idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")


def save_forecast(run_id: str, series_id: str, fc: pd.DataFrame, trace_id: str = "") -> None:
    client().insert(
        "forecasts",
        [
            [run_id, series_id, ts.to_pydatetime(), q10, q50, q90, settings.timestral_model, trace_id]
            # tz-aware UTC: naive datetimes are sent as local time and land hours off the series grid
            for ts, q10, q50, q90 in zip(_utc(fc.index), fc["q10"], fc["q50"], fc["q90"], strict=True)
        ],
        column_names=["run_id", "series_id", "ts", "q10", "q50", "q90", "model", "trace_id"],
    )


def record_decision(
    action_id: str,
    run_id: str,
    action: str,
    rationale: str,
    status: str,
    who: str,
    trace_url: str = "",
    payload: str = "{}",
) -> None:
    client().insert(
        "decisions",
        [[action_id, run_id, action, rationale, status, who, payload, trace_url]],
        column_names=["action_id", "run_id", "action", "rationale", "status", "decided_by", "payload", "trace_url"],
    )


def recent_decisions(limit: int = 50) -> pd.DataFrame:
    return client().query_df(
        "SELECT updated_at, status, action, decided_by, run_id, trace_url "
        "FROM decisions FINAL ORDER BY updated_at DESC LIMIT {n:UInt32}",
        parameters={"n": limit},
    )


def readonly_query(sql: str, max_rows: int = 50) -> pd.DataFrame:
    """For the agent's SQL tool: read-only at the server level, bounded output."""
    return client().query_df(
        sql,
        settings={
            "readonly": 1,
            "max_result_rows": max_rows,
            "result_overflow_mode": "break",
            "max_execution_time": 10,
        },
    )
