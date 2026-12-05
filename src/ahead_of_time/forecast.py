"""Timestral wrapper. Self-hosted: weights download once from Hugging Face, runs on CPU.

API reference: docs/vendor/timestral-README.md
"""

from functools import cache

import numpy as np
import pandas as pd
from langfuse import get_client, observe

from .config import settings

MAX_CONTEXT = 4096  # ~5.5 months hourly: plenty, and keeps CPU latency ~0.1 s


@cache
def model():
    from timestral import TimestralForecaster

    return TimestralForecaster.from_pretrained(settings.timestral_model)


def _r(x: np.ndarray) -> list[float | None]:
    return [None if np.isnan(v) else round(float(v), 2) for v in x]


# Raw capture would dump up to 4096 floats per call; log a summary the trace can be judged on instead.
@observe(name="timestral.forecast", as_type="generation", capture_input=False, capture_output=False)
def forecast(
    values: np.ndarray,
    horizon: int,
    levels: tuple[float, ...] = (0.1, 0.5, 0.9),
    known_covariates: np.ndarray | None = None,
) -> pd.DataFrame:
    """Forecast a single univariate series.

    values: 1-D history (NaN = missing). known_covariates: (C, T + horizon) or None, NaN = unknown.
    Returns a DataFrame with one row per future step and columns q10, q50, q90, ...
    """
    values = np.array(values, dtype=np.float32)[-MAX_CONTEXT:]
    ctx = values[None, None, :]  # (B=1, V=1, T)
    kwargs = {}
    if known_covariates is not None:
        kc = np.array(known_covariates, dtype=np.float32)
        kwargs["known_covariates"] = kc[None, :, -(len(values) + horizon) :]
    lf = get_client()
    lf.update_current_generation(
        model=settings.timestral_model,
        model_parameters={"prediction_length": horizon, "levels": [str(q) for q in levels]},
        input={"last_values": _r(values[-8:]), "context_length": len(values)},
        metadata={
            "context_length": len(values),
            "missing_share": round(float(np.isnan(values).mean()), 3) if len(values) else 1.0,
            "known_covariates": known_covariates is not None,
        },
    )
    fc = model().forecast(ctx, prediction_length=horizon, **kwargs)
    out = pd.DataFrame({f"q{round(q * 100):02d}": np.asarray(fc.quantile(q))[0, 0] for q in levels})
    summary: dict = {c: _r(out[c].to_numpy()) for c in out}
    if {"q10", "q50", "q90"} <= set(out):  # relative 80% band width: how unsure the model was
        width = (out["q90"] - out["q10"]) / out["q50"].abs().replace(0, np.nan)
        summary["rel_width_80"] = _r(width.to_numpy())
    lf.update_current_generation(output=summary)
    return out


def forecast_series(
    y: pd.Series,
    horizon: int,
    covariate: pd.Series | None = None,
    levels: tuple[float, ...] = (0.1, 0.5, 0.9),
) -> pd.DataFrame:
    """Forecast a regular time-indexed series; the result is indexed by future timestamps.

    `covariate` is a known-ahead series. It is aligned on
    history + horizon; steps where it isn't published yet are NaN, which Timestral handles.
    """
    freq = pd.infer_freq(pd.DatetimeIndex(y.index[-50:])) or "h"
    future = pd.date_range(y.index[-1], periods=horizon + 1, freq=freq)[1:]
    kc = None
    if covariate is not None:
        kc = covariate.reindex(y.index.append(future)).to_numpy()[None, :]
    fc = forecast(y.to_numpy(), horizon, levels=levels, known_covariates=kc)
    fc.index = future
    return fc
