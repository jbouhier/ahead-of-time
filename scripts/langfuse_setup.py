"""One-time (idempotent) Langfuse setup: prompts, score configs, eval dataset.

    uv run python scripts/langfuse_setup.py

- Prompts: pushes the in-code agent, fallback and critic prompts as a new version labelled
  `production`, only if the text changed. After that, edit them in the Langfuse UI; the agent picks
  up the production label within 60 s and every generation links to the version it used.
- Score configs: types and ranges for every score the agent, app and backtests send.
- Dataset `pharmacast-agent`: state x drug cases for offline experiments (scripts/eval_agent.py).
"""

import csv
import hashlib

from langfuse import get_client

from ahead_of_time import agent
from ahead_of_time.observability import PROMPT_LABEL, SCORE_CONFIGS

DATASET = "pharmacast-agent"
CONTEXT = (
    "Quarterly Medicaid pharmacy budget. Over-budget means a supplemental appropriation request; "
    "under-budget ties up funds. Buy-ahead is possible before announced price increases."
)


def push_prompts(lf) -> None:
    for name, text in (
        (agent.PROMPT_AGENT, agent.SYSTEM),
        (agent.PROMPT_FALLBACK, agent.FALLBACK_SYSTEM),
        (agent.PROMPT_CRITIC, agent.CRITIC_SYSTEM),
        (agent.PROMPT_REVISE, agent.REVISE_SYSTEM),
    ):
        try:
            current = lf.get_prompt(name, label=PROMPT_LABEL, cache_ttl_seconds=0)
            if current.prompt == text:
                print(f"prompt {name}: v{current.version} up to date")
                continue
        except Exception:  # noqa: BLE001 - not created yet
            pass
        p = lf.create_prompt(
            name=name, prompt=text, labels=[PROMPT_LABEL], tags=["pharmacast"], commit_message="sync from code"
        )
        print(f"prompt {name}: pushed v{p.version}")


def push_score_configs(lf) -> None:
    existing = {c.name for c in lf.api.score_configs.get(limit=100).data}
    for name, c in SCORE_CONFIGS.items():
        if name in existing:
            print(f"score config {name}: exists")
            continue
        kw = {"name": name, "data_type": c["data_type"], "description": c["desc"]}
        if c["data_type"] == "CATEGORICAL":
            kw["categories"] = [{"label": lab, "value": i} for i, lab in enumerate(c["categories"])]
        else:
            kw["min_value"] = c.get("min")
            if "max" in c:
                kw["max_value"] = c["max"]
        lf.api.score_configs.create(**kw)
        print(f"score config {name}: created")


def pick_cases() -> list[dict]:
    """10 cases with known held-out backtests: well- and badly-calibrated insulin, flu, other."""
    with agent.BACKTEST_CSV.open() as f:
        rows = list(csv.DictReader(f))
    by_vol = sorted(rows, key=lambda r: -float(r["recent_rx"]))
    ins = [r for r in by_vol if r["in_insulin"] == "True"]
    calibrated = [r for r in ins if float(r["coverage_80"]) >= 0.75][:4]
    narrow = [r for r in ins if float(r["coverage_80"]) < 0.7][:2]
    flu = [r for r in by_vol if r["in_flu"] == "True"][:2]
    other = [r for r in by_vol if r["in_main"] == "True" and r["in_insulin"] == "False"][:2]
    out = []
    for group, rs in (("insulin", calibrated), ("insulin_narrow_band", narrow), ("flu", flu), ("other", other)):
        for r in rs:
            _, state, drug = r["series_id"].split(":", 2)
            out.append({"group": group, "state": state, "drug": drug, "coverage_80": float(r["coverage_80"])})
    return out


def push_dataset(lf) -> None:
    lf.create_dataset(
        name=DATASET,
        description="State x drug cases with a held-out backtest on record. Input for agent experiments.",
    )
    for c in pick_cases():
        item_id = "pc-" + hashlib.sha1(f"{c['state']}:{c['drug']}".encode()).hexdigest()[:12]
        lf.create_dataset_item(
            dataset_name=DATASET,
            id=item_id,  # stable id: re-running updates instead of duplicating
            input={"state": c["state"], "drug": c["drug"], "horizon": 2, "context": CONTEXT},
            # what a good run must do: 2-4 proposals, cite q50/q90, budget amounts match the forecast
            expected_output={"n_proposals": [2, 4], "cites_range": 1.0, "amounts_match": 1.0},
            metadata={"group": c["group"], "backtest_coverage_80": c["coverage_80"]},
        )
        print(f"dataset item {c['group']:<20} {c['state']} {c['drug']}")


if __name__ == "__main__":
    lf = get_client()
    push_prompts(lf)
    push_score_configs(lf)
    push_dataset(lf)
    lf.flush()
