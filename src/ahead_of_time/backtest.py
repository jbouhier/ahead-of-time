"""Backtest on unseen data (hackathon rule #4).

Rolling origin: cut the history at N origins over the last weeks, forecast `horizon` steps from
each cut using only the past, and score against what actually happened. One window can be luck;
N windows is evidence.

- MASE < 1 → better than the in-sample one-season naive error; compare columns, lower wins.
- Baselines: seasonal naive ("same as yesterday") and, optionally, an external forecast
  (e.g. an official forecast you want to beat).
- coverage_80: share of actuals inside q10–q90; ~0.8 means the band is honest.
- `season` must match the data: 24 for hourly, 4 for the quarterly Medicaid `rx:` series.
  Batch report over many series: scripts/backtest_report.py → docs/RESULTS.md.
"""

import numpy as np
import pandas as pd
from langfuse import get_client, observe

from . import observability as obs
from .forecast import forecast


def seasonal_naive(train: np.ndarray, horizon: int, season: int) -> np.ndarray:
    return np.resize(train[-season:], horizon)


def mase(y: np.ndarray, yhat: np.ndarray, train: np.ndarray, season: int) -> float:
    scale = np.nanmean(np.abs(train[season:] - train[:-season]))
    return float(np.nanmean(np.abs(y - yhat)) / scale)


@observe(name="backtest")
def backtest(
    y: pd.Series,
    horizon: int,
    season: int = 24,
    windows: int = 8,
    covariate: pd.Series | None = None,
    benchmark: pd.Series | None = None,
    benchmark_name: str = "benchmark",
) -> dict:
    """Rolling-origin backtest over the last `windows × horizon` steps of `y`."""
    v = y.to_numpy(dtype=float)
    cov = covariate.reindex(y.index).to_numpy()[None, :] if covariate is not None else None
    bench = benchmark.reindex(y.index).to_numpy() if benchmark is not None else None
    rows, last = [], None
    for k in range(windows, 0, -1):
        end = len(v) - k * horizon
        train, test = v[:end], v[end : end + horizon]
        kc = cov[:, : end + horizon] if cov is not None else None
        fc = forecast(train, horizon, known_covariates=kc)
        q10, q50, q90 = (fc[c].to_numpy() for c in ("q10", "q50", "q90"))
        row = {
            "origin": y.index[end],
            "Timestral": mase(test, q50, train, season),
            "Seasonal naive": mase(test, seasonal_naive(train, horizon, season), train, season),
            "coverage_80": float(np.mean((test >= q10) & (test <= q90))),
        }
        if bench is not None:
            row[benchmark_name] = mase(test, bench[end : end + horizon], train, season)
        rows.append(row)
        last = pd.DataFrame({"actual": test, "q10": q10, "q50": q50, "q90": q90}, index=y.index[end : end + horizon])
    per_window = pd.DataFrame(rows).set_index("origin")
    m = per_window.mean()
    try:  # Langfuse eval scores on this backtest trace
        obs.score_trace("backtest_mase", float(m["Timestral"]), comment="Timestral, held-out")
        obs.score_trace("backtest_mase_naive", float(m["Seasonal naive"]))
        obs.score_trace("backtest_coverage_80", float(m["coverage_80"]), comment="target 0.80")
    except Exception:  # noqa: BLE001 — scoring must never break a backtest
        pass
    try:
        trace_url = get_client().get_trace_url() or ""
    except Exception:  # noqa: BLE001
        trace_url = ""
    return {
        "trace_url": trace_url,
        "per_window": per_window,
        "mean": m,
        "last_window": last,
        "horizon": horizon,
        "windows": windows,
    }
