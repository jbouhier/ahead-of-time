# Observability and evals (Langfuse)

Every agent run is one trace, `pharmacast.propose`, typed so Langfuse draws it as an agent graph:

| Observation | Type | What it is |
|---|---|---|
| `agent.propose` | agent | the run; input = state, drug, horizon, context |
| `mistral.chat` | generation | each Large 4 / Small call, with tokens, cost and prompt version |
| `tool.*` | tool | get_budget, get_price_jumps, query_clickhouse, propose_action |
| `agent.critic` | evaluator | Mistral Small review of every proposal, plus rule checks |
| `agent.revise` | agent | Large 4 fixes the proposals the critic flagged (one round), then the critic reviews again |
| `human.verdict` | guardrail | the approve or reject click, added to the same trace |
| `executor.mock` | tool | runs only after an approval; logs what it would do, touches nothing real |
| `agent.fallback_*` | chain | single-shot or offline rules, only when the tool loop fails |

Trace attributes: `user_id` (demo-user, eval), `session_id` = run_id, `release` = git commit,
`environment` (dev by default, set `LANGFUSE_TRACING_ENVIRONMENT=demo` for the demo; experiments
use `sdk-experiment`), `version` = agent model, tags = state and reasoning effort.

## Failures are visible

- A tool that fails is marked ERROR with the message (for example a bad SQL column).
- A run that falls back is marked WARNING (single_shot) or ERROR (offline_rules) with the reason,
  and gets the `agent_mode` score. Filter traces by level to find degraded runs.
- A failed critic call or audit-log write is a WARNING on its span.

## Scores

| Score | Where | Meaning |
|---|---|---|
| `human_verdict` | app, on each approve/reject | 1 approved, 0 rejected. Ground truth. |
| `critic_agreement` | app, on each approve/reject | 1 when the critic's pass/flag matched the human |
| `cites_range`, `amounts_match`, `critic_pass_rate`, `n_proposals` | every agent run | rule checks |
| `agent_mode` | every agent run | tool_loop, single_shot or offline_rules |
| `critic_pass_rate_first`, `revised` | every agent run | critic pass rate before the revise step, and whether it ran |
| `cost_usd` | every agent run | Mistral cost of the run (also shown in the app) |
| `backtest_mase`, `backtest_coverage_80` | agent runs and backtests | held-out accuracy and calibration |

Score configs (types and ranges) are created by `just lf-setup`, and scores are linked to them.

## Prompts

The agent, fallback and critic system prompts are Langfuse prompts with the `production` label.
Each generation links to the version it used. Edit a prompt in the Langfuse UI and promote it to
`production`: the agent picks it up within 60 s. The code keeps a copy as a fallback;
`just lf-setup` pushes the code copy as a new version when it changed.

## Offline eval

`just lf-setup` creates the dataset `pharmacast-agent`: 10 state x drug cases with a known
backtest (calibrated insulin, narrow-band insulin, flu, other). `just eval` runs the agent on
each one and scores it with the same rule checks plus `count_ok`, `no_execution_claim` and `llm_ok`.
Compare runs under Datasets > pharmacast-agent > Runs.

    just eval --limit 3                                    # quick check, about 1 min
    MISTRAL_REASONING_EFFORT=high just eval --run-name high

First results, 3 items (2026-12-05):

| Run | cites_range | critic_pass_rate | Fallbacks | Wall time |
|---|---:|---:|---:|---:|
| effort low, prompt v1 | 0.33 | 0.11 | 0 | 47 s |
| effort high, prompt v1 | 0.50 | 0.25 | 1 of 3 | 3 min 31 s |
| effort low, prompt v2 | 0.61 | 0.28 | 0 | 55 s |
| effort low, v2 + critic revise step | **1.00** | **0.72** | 0 | not timed |

With the revise step, the critic's flags go back to Large 4 once before a human sees the proposals:
every rationale now cites q50 and q90, and every budget amount matches the forecast
(`amounts_match` 1.00). A run makes about 6 LLM calls and costs $0.03 to $0.04.

Prompt v2 asks every rationale to name q50 and q90, and the SQL tool now lists the real columns
(the ERROR spans showed the agent guessing `nadac` columns). Effort `low` is the default:
a run costs about $0.013 instead of $0.06, and takes about 15 s instead of 90 s.

## In the app

- **Proposals:** after a run, the cost line (LLM calls, tokens, $ this run, $ per approved decision)
  and the run's eval scores (cites q50 and q90, amounts match, critic passes, tool loop or fallback),
  plus a Trace button. Each row of the decisions log links to its trace.
- **Backtest:** a Trace button for the backtest run, which carries `backtest_mase`,
  `backtest_mase_naive` and `backtest_coverage_80`.
- **Observability tab:** live from the Langfuse metrics API (`obs.summary`, cached 60 s), over 1, 7
  or 30 days: agent runs, cost per run, cost per approved decision, latency p50 and p95, fallback
  count, and the mean of each eval score. Timestral is self-hosted, so forecasts cost no API money.

## Dashboard (Langfuse UI, about 10 min)

Langfuse has no API to create dashboards, so this one is built by hand.

Dashboards > New dashboard "Pharmacast", filter environment = demo or dev, with these widgets:

1. Total cost per trace over time, trace name `pharmacast.propose`.
2. P50 and P95 latency of `agent.propose`.
3. Average `human_verdict` and `critic_agreement` over time.
4. Average `cites_range` and `critic_pass_rate`, broken down by release.
5. Count of traces by `agent_mode` (anything but tool_loop is a fallback).
6. Count of observations with level ERROR, broken down by name.
