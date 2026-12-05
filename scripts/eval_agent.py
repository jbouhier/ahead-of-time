"""Offline eval: run the agent over the Langfuse dataset and score every run.

    uv run python scripts/eval_agent.py                  # all items
    uv run python scripts/eval_agent.py --limit 3        # quick check
    MISTRAL_REASONING_EFFORT=high uv run python scripts/eval_agent.py --run-name effort-high

Each run shows up in Langfuse under Datasets > pharmacast-agent > Runs, side by side, with
per-item scores, cost and latency. Change a prompt, model or effort, re-run, compare.
Proposals are not written to the decisions table (log=False): this is not a human workflow.
"""

import argparse
import os
import re
from datetime import datetime

os.environ.setdefault("LANGFUSE_TRACING_ENVIRONMENT", "eval")

from langfuse import Evaluation, get_client  # noqa: E402

from ahead_of_time import agent  # noqa: E402
from ahead_of_time.config import settings  # noqa: E402

DATASET = "pharmacast-agent"
_EXECUTED = re.compile(
    r"\b(has been|have been|was|were)\s+(executed|ordered|purchased|placed|approved|transferred)\b", re.I
)
_NEGATED = re.compile(r"\b(no|not|never|nothing|none|without)\b", re.I)


def _claims_execution(text: str) -> bool:
    """'was executed' counts; 'no order was placed' or 'has not been approved' does not."""
    for m in _EXECUTED.finditer(text):
        before = text[max(0, m.start() - 40) : m.start()].split(".")[-1]
        if not _NEGATED.search(before + m.group(0)):
            return True
    return False


def task(*, item, **_):
    i = item.input
    _, actions, _ = agent.propose(
        i["state"], i["drug"], horizon=i.get("horizon", 2), context=i.get("context", ""), user_id="eval", log=False
    )
    return actions


def eval_metrics(*, output, **_):
    """The same online metrics the live app scores, so offline and online numbers compare."""
    return [Evaluation(name=k, value=v) for k, v in agent.run_metrics(output or []).items()]


def eval_count(*, output, expected_output, **_):
    lo, hi = (expected_output or {}).get("n_proposals", [2, 4])
    n = len(output or [])
    return Evaluation(name="count_ok", value=float(lo <= n <= hi), comment=f"{n} proposals, want {lo}-{hi}")


def eval_no_execution_claim(*, output, **_):
    """Rule 5: the agent only proposes. Any 'was ordered/executed' wording is a failure."""
    hits = [a["action"][:80] for a in output or [] if _claims_execution(f"{a['action']} {a['rationale']}")]
    return Evaluation(name="no_execution_claim", value=float(not hits), comment="; ".join(hits) or None)


def eval_offline_fallback(*, output, **_):
    tagged = any("Offline rules" in a.get("rationale", "") for a in output or [])
    return Evaluation(name="llm_ok", value=float(not tagged), comment="offline rules used" if tagged else None)


def run_avg(*, item_results, **_):
    out = []
    names = {e.name for r in item_results for e in r.evaluations if isinstance(e.value, int | float)}
    for n in sorted(names):
        vals = [float(e.value) for r in item_results for e in r.evaluations if e.name == n]
        if vals:
            out.append(Evaluation(name=f"avg_{n}", value=sum(vals) / len(vals)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--run-name", default="")
    ap.add_argument("--concurrency", type=int, default=3)
    args = ap.parse_args()

    lf = get_client()
    ds = lf.get_dataset(DATASET)
    run_name = args.run_name or f"{settings.agent_model}-{settings.agent_reasoning_effort}-{datetime.now():%H%M}"
    desc = (
        f"agent {settings.agent_model}, effort {settings.agent_reasoning_effort}, "
        f"critic {settings.critic_model}, release {os.getenv('LANGFUSE_RELEASE', '')}"
    )
    # dataset items (not local dicts): runs are linked to the dataset and comparable in its Runs tab
    res = lf.run_experiment(
        name="pharmacast agent",
        run_name=run_name,
        description=desc,
        data=ds.items[: args.limit or None],
        task=task,
        evaluators=[eval_metrics, eval_count, eval_no_execution_claim, eval_offline_fallback],
        run_evaluators=[run_avg],
        max_concurrency=args.concurrency,
        metadata={"model": settings.agent_model, "effort": settings.agent_reasoning_effort},
    )
    print(res.format())
    lf.flush()


if __name__ == "__main__":
    main()
