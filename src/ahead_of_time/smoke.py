"""Smoke tests: `uv run ahead-of-time` — every line should say OK."""

import numpy as np

from .config import settings


def _check(name, fn):
    try:
        detail = fn()
        print(f"OK    {name}{' — ' + str(detail) if detail else ''}")
    except Exception as e:  # noqa: BLE001
        print(f"FAIL  {name} — {type(e).__name__}: {e}")


def _mistral():
    from mistralai.client import Mistral

    r = Mistral(api_key=settings.mistral_api_key).chat.complete(
        model=settings.agent_model, messages=[{"role": "user", "content": "Say pong"}], max_tokens=5
    )
    return r.choices[0].message.content


def _timestral():
    from .forecast import forecast

    t = np.arange(500)
    fc = forecast(np.sin(t / 24 * 2 * np.pi) * 10 + 50, horizon=24)
    return f"{settings.timestral_model}, q50[0]={fc['q50'].iloc[0]:.2f}"


def _clickhouse():
    from .db import client, init_schema

    init_schema()
    return f"{settings.ch_host} v{client().server_version}"


def _langfuse():
    from langfuse import get_client

    if not get_client().auth_check():
        raise RuntimeError("auth_check failed")
    return "auth ok"


def run():
    _check("mistral", _mistral)
    _check("timestral", _timestral)
    _check("clickhouse", _clickhouse)
    _check("langfuse", _langfuse)
    from langfuse import get_client

    get_client().flush()
