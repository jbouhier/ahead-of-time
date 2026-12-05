"""Langfuse plumbing shared by the agent, the app and the eval scripts.

- Prompts live in Langfuse (versioned, label `production`); the code keeps a fallback copy so the
  demo still runs offline. Each generation is linked to the prompt version it used.
- Scores are typed by score configs (ranges, categories) so dashboards and annotation work.
- The human approve/reject click is the ground-truth score (`human_verdict`), and it is compared
  with the critic's verdict (`critic_agreement`).
"""

from functools import cache
from typing import Any

from langfuse import get_client

PROMPT_LABEL = "production"

# name -> (data_type, min, max | categories, description). Created by scripts/langfuse_setup.py.
SCORE_CONFIGS: dict[str, dict[str, Any]] = {
    "human_verdict": {"data_type": "NUMERIC", "min": 0, "max": 1, "desc": "1 = approved, 0 = rejected"},
    "critic_agreement": {"data_type": "NUMERIC", "min": 0, "max": 1, "desc": "1 = critic verdict matched the human"},
    "cites_range": {"data_type": "NUMERIC", "min": 0, "max": 1, "desc": "Share of proposals citing q50 and q90"},
    "amounts_match": {"data_type": "NUMERIC", "min": 0, "max": 1, "desc": "Budget amounts within 2% of forecast"},
    "critic_pass_rate": {"data_type": "NUMERIC", "min": 0, "max": 1, "desc": "Share of proposals the critic passed"},
    "critic_pass_rate_first": {"data_type": "NUMERIC", "min": 0, "max": 1, "desc": "Critic pass rate before revise"},
    "revised": {"data_type": "NUMERIC", "min": 0, "max": 1, "desc": "1 = critic flags sent back for a revision"},
    "cost_usd": {"data_type": "NUMERIC", "min": 0, "desc": "Mistral cost of the run, USD"},
    "n_proposals": {"data_type": "NUMERIC", "min": 0, "max": 4, "desc": "Proposals in the run"},
    "backtest_mase": {"data_type": "NUMERIC", "min": 0, "desc": "Held-out MASE, lower is better"},
    "backtest_mase_naive": {"data_type": "NUMERIC", "min": 0, "desc": "Held-out MASE of the seasonal naive baseline"},
    "backtest_coverage_80": {"data_type": "NUMERIC", "min": 0, "max": 1, "desc": "q10-q90 coverage, target 0.80"},
    "realized_abs_pct_error": {"data_type": "NUMERIC", "min": 0, "desc": "Mean |actual - q50| / actual rx"},
    "realized_in_80": {"data_type": "NUMERIC", "min": 0, "max": 1, "desc": "Share of realized quarters inside q10-q90"},
    "budget_vs_actual": {"data_type": "NUMERIC", "min": 0, "desc": "Budget / actual spend, 1 = exact"},
    "budget_covered": {"data_type": "NUMERIC", "min": 0, "max": 1, "desc": "1 = the budget covered actual spend"},
    "agent_mode": {
        "data_type": "CATEGORICAL",
        "categories": ["tool_loop", "single_shot", "offline_rules"],
        "desc": "Which path produced the proposals; anything but tool_loop is a fallback",
    },
}


@cache
def score_config_ids() -> dict[str, str]:
    """name -> config id, read once. Empty if Langfuse is unreachable (scores still go out untyped)."""
    try:
        cfgs = get_client().api.score_configs.get(limit=100).data
        return {c.name: c.id for c in cfgs if not getattr(c, "is_archived", False)}
    except Exception:  # noqa: BLE001
        return {}


def _typed(name: str, value: float | str) -> dict[str, Any]:
    kw: dict[str, Any] = {"name": name, "value": value}
    if isinstance(value, str):
        kw["data_type"] = "CATEGORICAL"
    if cid := score_config_ids().get(name):
        kw["config_id"] = cid
    return kw


def score_trace(name: str, value: float | str, comment: str | None = None) -> None:
    """Score the trace currently being recorded."""
    get_client().score_current_trace(**_typed(name, value), comment=comment)


def score(trace_id: str, name: str, value: float | str, comment: str | None = None, **kw: Any) -> None:
    """Score a past trace by id (e.g. a human verdict minutes after the run)."""
    get_client().create_score(trace_id=trace_id, **_typed(name, value), comment=comment, **kw)


def prompt(name: str, fallback: str):
    """Langfuse text prompt (versioned) with the in-code copy as fallback.

    Returns the prompt client: `.prompt` is the text, `.version` the version, `.is_fallback` tells if
    Langfuse was unreachable. The SDK caches for 60 s, so edits in the Langfuse UI apply live.
    """
    return get_client().get_prompt(name, label=PROMPT_LABEL, fallback=fallback, cache_ttl_seconds=60)


def record_human_verdict(action: dict, verdict: str, who: str) -> None:
    """Ground truth: the human's approve/reject, scored on the agent run that proposed the action."""
    tid = action.get("trace_id")
    if not tid:
        return
    approved = verdict == "approved"
    meta = {"action_id": action.get("id"), "kind": action.get("kind"), "decided_by": who}
    score(
        tid,
        "human_verdict",
        1.0 if approved else 0.0,
        comment=f"{verdict}: {action.get('action', '')[:200]}",
        score_id=f"{action.get('id')}-human",  # idempotent: re-clicks overwrite, never double count
        metadata=meta,
    )
    critic = (action.get("critic") or {}).get("verdict")
    if critic in ("pass", "flag"):
        agrees = (critic == "pass") == approved
        score(
            tid,
            "critic_agreement",
            1.0 if agrees else 0.0,
            comment=f"critic {critic}, human {verdict}",
            score_id=f"{action.get('id')}-critic-agreement",
            metadata=meta,
        )
    get_client().flush()


def summary(days: int = 7) -> dict[str, Any]:
    """Langfuse metrics for the app's observability panel: the same numbers a dashboard would show.

    Reads the v2 metrics API (real time). Returns {} if Langfuse is unreachable.
    """
    import json
    from datetime import UTC, datetime, timedelta

    now = datetime.now(UTC)
    window = {"fromTimestamp": (now - timedelta(days=days)).isoformat(), "toTimestamp": now.isoformat()}

    def q(body: dict) -> list[dict]:
        return get_client().api.metrics.metrics(query=json.dumps({**body, **window})).data

    try:
        runs = q(
            {
                "view": "observations",
                "metrics": [
                    {"measure": "count", "aggregation": "count"},
                    {"measure": "latency", "aggregation": "p50"},
                    {"measure": "latency", "aggregation": "p95"},
                ],
                "filters": [{"column": "name", "operator": "=", "value": "agent.propose", "type": "string"}],
            }
        )
        cost = q(
            {
                "view": "observations",
                "metrics": [{"measure": "totalCost", "aggregation": "sum"}],
                "filters": [{"column": "traceName", "operator": "=", "value": "pharmacast.propose", "type": "string"}],
            }
        )
        scores = q(
            {
                "view": "scores-numeric",
                "dimensions": [{"field": "name"}],
                "metrics": [{"measure": "value", "aggregation": "avg"}, {"measure": "count", "aggregation": "count"}],
                "filters": [{"column": "traceName", "operator": "=", "value": "pharmacast.propose", "type": "string"}],
            }
        )
        modes = q(
            {
                "view": "scores-categorical",
                "dimensions": [{"field": "stringValue"}],
                "metrics": [{"measure": "count", "aggregation": "count"}],
                "filters": [{"column": "name", "operator": "=", "value": "agent_mode", "type": "string"}],
            }
        )
    except Exception:  # noqa: BLE001
        return {}
    r = runs[0] if runs else {}
    n = int(r.get("count_count") or 0)
    total = float((cost[0] if cost else {}).get("sum_totalCost") or 0)
    sc = {s["name"]: (float(s["avg_value"]), int(s["count_count"])) for s in scores}
    approved = round(sc.get("human_verdict", (0, 0))[0] * sc.get("human_verdict", (0, 0))[1])
    m = {s["stringValue"]: int(s["count_count"]) for s in modes}
    return {
        "days": days,
        "runs": n,
        "p50_s": float(r.get("p50_latency") or 0) / 1000,
        "p95_s": float(r.get("p95_latency") or 0) / 1000,
        "cost_total": total,
        "cost_per_run": total / n if n else 0.0,
        "approved": approved,
        "cost_per_approved": total / approved if approved else None,
        "fallbacks": sum(v for k, v in m.items() if k != "tool_loop"),
        "modes": m,
        "scores": sc,
    }
