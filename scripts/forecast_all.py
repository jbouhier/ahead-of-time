"""Forecast every rx: series and backtest each one, stored in ClickHouse for state-wide budgets.

    uv run python scripts/forecast_all.py        # about 4 min on CPU, all ~20k series

- `forecasts`: the next HORIZON quarters for every series, q10/q50/q90, one run_id `batch-...`.
- `backtest`: per series held-out MASE (Timestral and seasonal naive) and 80% coverage, same
  rolling origin as scripts/backtest_report.py (4 windows x 2 quarters).
`budget.state_portfolio()` then joins both with prices in SQL to give a whole-state budget.
One Langfuse trace per run (`forecast.batch_all`).
"""

import time
from datetime import UTC, datetime

import numpy as np
import pandas as pd
from backtest_report import HORIZON, SEASON, WINDOWS, forecast_batch, load_matrix
from langfuse import get_client, observe

from ahead_of_time.backtest import mase, seasonal_naive
from ahead_of_time.config import settings
from ahead_of_time.db import client, init_schema


@observe(name="forecast.batch_all")
def run() -> str:
    init_schema()
    lf = get_client()
    wide = load_matrix()
    wide = wide.loc[:, wide.notna().all()]
    ids, v = wide.columns.tolist(), wide.to_numpy(dtype=float).T  # (B, T)
    T = v.shape[1]
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M")
    run_id = f"batch-{stamp}"
    print(f"{len(ids)} series, {T} quarters, run {run_id}", flush=True)

    # backtest: per series mean over the windows
    tm, nv, cov = (np.zeros(len(ids)) for _ in range(3))
    for k in range(WINDOWS, 0, -1):
        end = T - k * HORIZON
        train, test = v[:, :end], v[:, end : end + HORIZON]
        q = forecast_batch(train)
        for b in range(len(ids)):
            tm[b] += mase(test[b], q[b, :, 1], train[b], SEASON) / WINDOWS
            nv[b] += mase(test[b], seasonal_naive(train[b], HORIZON, SEASON), train[b], SEASON) / WINDOWS
            cov[b] += float(np.mean((test[b] >= q[b, :, 0]) & (test[b] <= q[b, :, 2]))) / WINDOWS
        print(f"backtest window {WINDOWS - k + 1}/{WINDOWS} done", flush=True)
    bt = [[run_id, s, float(a), float(n), float(c)] for s, a, n, c in zip(ids, tm, nv, cov, strict=True)]
    client().insert("backtest", bt, column_names=["run_id", "series_id", "mase", "mase_naive", "coverage_80"])

    # forecast: the next HORIZON quarters from all history
    q = np.clip(forecast_batch(v), 0, None)
    future = pd.date_range(wide.index[-1], periods=HORIZON + 1, freq="QS", tz="UTC")[1:]
    trace_id = lf.get_current_trace_id() or ""
    rows = [
        [run_id, s, ts.to_pydatetime(), *map(float, q[b, h]), settings.timestral_model, trace_id]
        for b, s in enumerate(ids)
        for h, ts in enumerate(future)
    ]
    client().insert(
        "forecasts", rows, column_names=["run_id", "series_id", "ts", "q10", "q50", "q90", "model", "trace_id"]
    )
    finite = np.isfinite(tm) & np.isfinite(nv)
    lf.score_current_trace(name="backtest_mase", value=float(np.median(tm[finite])), comment=f"median, {len(ids)}")
    lf.score_current_trace(name="backtest_coverage_80", value=float(cov.mean()), comment="target 0.80")
    lf.update_current_span(output={"run_id": run_id, "series": len(ids), "forecast_rows": len(rows)})
    print(f"stored {len(rows)} forecast rows and {len(bt)} backtest rows", flush=True)
    return run_id


if __name__ == "__main__":
    t = time.time()
    rid = run()
    get_client().flush()
    print(f"{rid} in {time.time() - t:.0f} s")
