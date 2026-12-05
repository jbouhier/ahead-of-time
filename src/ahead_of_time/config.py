"""Settings loaded from .env (or the host's secrets when deployed)."""

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).parent,
            capture_output=True,
            text=True,
            timeout=2,
        )
        return out.stdout.strip()
    except Exception:  # noqa: BLE001 - no git on the deploy host
        return ""


# Langfuse reads these when its client starts: every trace carries the code version and where it ran,
# so demo runs, dev runs and eval runs can be filtered apart and compared across commits.
os.environ.setdefault("LANGFUSE_TRACING_ENVIRONMENT", "dev")
if sha := os.getenv("LANGFUSE_RELEASE") or _git_sha():
    os.environ["LANGFUSE_RELEASE"] = sha


@dataclass(frozen=True)
class Settings:
    mistral_api_key: str = os.getenv("MISTRAL_API_KEY", "")
    agent_model: str = os.getenv("MISTRAL_AGENT_MODEL", "mistral-large-4-0")
    # Critic: a second, cheaper role that reviews proposals before a human sees them.
    critic_model: str = os.getenv("MISTRAL_CRITIC_MODEL", "mistral-small-latest")
    # Large 4 thinks at length by default (8k output tokens on round 1). low = cheaper, faster rounds.
    agent_reasoning_effort: str = os.getenv("MISTRAL_REASONING_EFFORT", "low")
    timestral_model: str = os.getenv("TIMESTRAL_MODEL", "mistralai/Timestral-209M")
    ch_host: str = os.getenv("CLICKHOUSE_HOST", "localhost")
    ch_port: int = int(os.getenv("CLICKHOUSE_PORT", "8123"))
    ch_user: str = os.getenv("CLICKHOUSE_USER", "default")
    ch_password: str = os.getenv("CLICKHOUSE_PASSWORD", "")
    ch_database: str = os.getenv("CLICKHOUSE_DATABASE", "default")
    ch_secure: bool = os.getenv("CLICKHOUSE_SECURE", "false").lower() == "true"
    # Shared-prototype gate. Empty = no password (local dev).
    app_password: str = os.getenv("APP_PASSWORD", "")
    # Make agent traces viewable by link without a Langfuse login (demo recordings, judges).
    public_traces: bool = os.getenv("LANGFUSE_PUBLIC_TRACES", "false").lower() == "true"


# USD per 1M tokens (input, output) for Langfuse cost_details. Langfuse has no price for
# mistral-large-4-0, so without this every run costs $0. Override via MISTRAL_PRICE_<MODEL>="in,out".
_DEFAULT_PRICES = {
    "mistral-large-4-0": (1.36, 4.18),
    "mistral-large-latest": (1.36, 4.18),
    "mistral-small-latest": (0.10, 0.30),
}


def price_per_mtok(model: str) -> tuple[float, float]:
    env = os.getenv("MISTRAL_PRICE_" + model.upper().replace("-", "_"))
    if env:
        i, o = (float(x) for x in env.split(","))
        return i, o
    return _DEFAULT_PRICES.get(model, (0.0, 0.0))


settings = Settings()
