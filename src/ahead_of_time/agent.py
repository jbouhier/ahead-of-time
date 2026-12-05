"""Prescriptive agent: Mistral Large 4 turns a Timestral budget forecast into proposed actions.

Timestral forecasts; the agent decides. Actions are only *proposed* here — the
`propose_action` tool merely collects them; a human approves each one (rule #5).
Every run is traced in Langfuse (rule #3).

Two roles:
1. Proposer — Large 4 calls tools (get_budget, get_price_jumps, query_clickhouse,
   propose_action) for up to MAX_ROUNDS. If tool calling misbehaves or yields no
   proposals, fall back to a single-shot JSON call with the data pre-fetched.
2. Critic — Mistral Small reviews every proposal before the human sees it: does it cite
   q50 and q90, does the amount match get_budget, how well calibrated was Timestral on
   this series in the backtest. Deterministic checks run first; the LLM adds a verdict.
3. Reviser: when the critic flags a proposal, its notes go back to Large 4 for one revision
   round, then the critic reviews again. The handoff is a separate `agent.revise` step.
4. Human gate: `apply_verdict` records approve/reject on the same trace; only approved actions
   reach `executor.mock`, which logs what it would do and touches nothing real.
Risk tiers: buy-aheads and amounts >= $1M are high risk, info-only actions are low risk (no
approval needed), the rest medium. Every run gets Langfuse scores (cites_range, amounts_match,
critic_pass_rate, critic_pass_rate_first, revised, backtest_*) and its cost.
"""

import csv
import json
import re
import uuid
from contextvars import ContextVar
from functools import cache
from pathlib import Path
from typing import Any

import pandas as pd
from langfuse import get_client, observe, propagate_attributes
from langfuse.types import TraceContext
from mistralai.client import Mistral

from . import observability as obs
from .config import price_per_mtok, settings

PROMPT_AGENT = "pharmacast-agent-system"
PROMPT_FALLBACK = "pharmacast-agent-fallback"
PROMPT_CRITIC = "pharmacast-critic-system"
PROMPT_REVISE = "pharmacast-revise-system"

MAX_ROUNDS = 5
# Replay cut (YYYY-MM-DD): get_budget only sees quarters before it. None = live run.
_AS_OF: ContextVar[str | None] = ContextVar("as_of", default=None)
# Token and dollar totals for the run in progress (every _chat call adds to it).
_COST: ContextVar[dict | None] = ContextVar("cost", default=None)
KINDS = ("budget", "buy_ahead", "other")
HIGH_RISK_USD = 1_000_000  # at or above: high risk
LOW_RISK_USD = 50_000  # info-only ("other") actions below this need no approval
# Strongly seasonal drugs where seasonal naive beat Timestral in the backtest (docs/RESULTS.md).
SEASONAL_HINTS = ("OSELTAMIVI", "TAMIFLU", "XOFLUZA", "RELENZA")

SYSTEM = """You are Pharmacast, a Medicaid pharmacy budget analyst for a US state.
Timestral (a time-series model) forecasts quarterly prescriptions per state x drug as
a probabilistic band (q10 / q50 / q90); budget = prescriptions x price per Rx (USD).
Your job: turn that forecast into 2-4 concrete, cost-aware budget decisions.

Rules:
- Always call get_budget first, then get_price_jumps to check recent NADAC price jumps.
- Reason on the uncertainty band, not just the median: e.g. budget at q50 and hold a
  contingency reserve up to q90; flag the q10 downside if relevant.
- Cite exact numbers (USD, quarters, % jumps) in every rationale. Round to $0.1M or $1k.
- Every rationale names both the q50 and the q90 dollar figures it relies on, written
  as "q50 $X" and "q90 $Y", even for buy-ahead or monitoring actions.
- get_budget returns a `backtest` block. If backtest.budget_at is "q90" (Timestral lost to
  the seasonal naive baseline on held-out quarters, or its band ran narrow), set the base
  budget at the q90 total, not q50, and say why in one sentence. The q90 base already
  covers the upside, so do not add a q90 - q50 reserve on top of it.
- If a relevant drug just jumped in price, consider a buy-ahead (pre-purchase at the
  old price for the forecast quarter volume) and quantify the saving.
- Record each recommendation with propose_action (2-4 total), with amount_usd set.
- You only PROPOSE. Never claim anything was executed, ordered or approved: a human
  approves each action. When done, reply with a one-paragraph summary and stop.
- Write plainly: short sentences, no em or en dashes, no emoji, no filler."""

TOOLS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "get_budget",
            "description": "Timestral budget forecast for a state x drug: per future quarter, "
            "prescriptions q10/q50/q90, USD q10/q50/q90 and price per Rx.",
            "parameters": {
                "type": "object",
                "properties": {
                    "state": {"type": "string", "description": "2-letter state, e.g. TX"},
                    "drug": {"type": "string", "description": "Drug product name"},
                },
                "required": ["state", "drug"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_price_jumps",
            "description": "Recent NADAC unit-price jumps (>=10% in the last 8 weeks): "
            "drug, ndc, old, new, pct, effective_date.",
            "parameters": {
                "type": "object",
                "properties": {"state": {"type": "string", "description": "2-letter state"}},
                "required": ["state"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_clickhouse",
            "description": "Read-only ClickHouse SQL (max 50 rows). Tables: "
            "series(series_id 'rx:STATE:DRUG', ts, value), "
            "sdud(state, product_name, ndc, year, quarter, number_of_prescriptions, units_reimbursed, "
            "total_amount_reimbursed), "
            "nadac(ndc_description, ndc, nadac_per_unit, effective_date String, pricing_unit, as_of_date String; "
            "national prices, no state column; join sdud on ndc). "
            "Exact column names only, no FORMAT clause. Use sparingly: get_budget and "
            "get_price_jumps already cover most needs.",
            "parameters": {
                "type": "object",
                "properties": {"sql": {"type": "string"}},
                "required": ["sql"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "propose_action",
            "description": "Record ONE proposed action for human approval. Does not execute.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "description": "Imperative, one line"},
                    "rationale": {"type": "string", "description": "Why, citing numbers"},
                    "risk_if_ignored": {"type": "string"},
                    "amount_usd": {"type": "number", "description": "Dollar amount at stake"},
                    "kind": {"type": "string", "enum": list(KINDS)},
                },
                "required": ["action", "rationale", "risk_if_ignored", "amount_usd", "kind"],
            },
        },
    },
]


# --- data access (real budget.py when available, clearly-marked stub otherwise) ---


def _budget_mod():
    try:
        from . import budget

        if hasattr(budget, "budget_for") and hasattr(budget, "price_jumps"):
            return budget
    except Exception:  # noqa: BLE001 — teammate module may be mid-edit
        pass
    return None


def _stub_budget_for(state: str, drug: str, horizon: int = 2) -> pd.DataFrame:
    """STUB (fallback only): seasonal-naive band from history, price from sdud."""
    from . import db

    s = db.load_series(f"rx:{state}:{drug}")
    p = db.readonly_query(
        "SELECT sum(total_amount_reimbursed) / nullIf(sum(number_of_prescriptions), 0) AS p "
        f"FROM sdud WHERE state = '{state}' AND startsWith(product_name, '{drug}') "
        "AND year = (SELECT max(year) FROM sdud)"
    )
    price = float(p["p"].iloc[0] or 300.0) if len(p) else 300.0
    last = pd.to_datetime(s["ts"].iloc[-1])
    idx = pd.date_range(last + pd.offsets.QuarterBegin(1), periods=horizon, freq="QS")
    base = s["value"].iloc[-4:].to_numpy()[:horizon]
    df = pd.DataFrame({"rx_q50": base}, index=idx)
    df["rx_q10"], df["rx_q90"] = df.rx_q50 * 0.88, df.rx_q50 * 1.12
    df["price_per_rx"] = price
    for q in ("q10", "q50", "q90"):
        df[q] = df[f"rx_{q}"] * price
    return df


def _tool_get_budget(state: str, drug: str, horizon: int = 2) -> str:
    trace_id = get_client().get_current_trace_id() or ""
    return _budget_json(state, drug, horizon, _AS_OF.get(), trace_id)


@cache  # one Timestral run per trace: the critic reuses what the proposer saw, and the run is stored under it
def _budget_json(state: str, drug: str, horizon: int, as_of: str | None, trace_id: str) -> str:
    mod = _budget_mod()
    df = mod.budget_for(state, drug, horizon=horizon, as_of=as_of) if mod else _stub_budget_for(state, drug, horizon)
    df = df.copy()
    df.index = pd.DatetimeIndex(df.index).to_period("Q").strftime("%YQ%q")
    cols = [c for c in ("rx_q10", "rx_q50", "rx_q90", "q10", "q50", "q90", "price_per_rx") if c in df]
    out = df[cols].astype(float).round(2).to_dict(orient="index")
    total = {q: round(float(df[q].sum()), 0) for q in ("q10", "q50", "q90") if q in df}
    return json.dumps(
        {
            "state": state,
            "drug": drug,
            "source": "budget" if mod else "STUB",
            "as_of": as_of,
            "quarters": out,
            "total_usd": total,
            "backtest": backtest_guidance(state, drug),
        }
    )


def _tool_get_price_jumps(state: str) -> str:
    mod = _budget_mod()
    jumps = mod.price_jumps(state=state, weeks=8, min_pct=10.0, limit=10) if mod else []
    return json.dumps(jumps, default=str)


def _tool_query_clickhouse(sql: str) -> str:
    from . import db

    return db.readonly_query(sql, max_rows=50).to_csv(index=False)


# --- LLM + loop ---


def _text(content) -> str:
    """Large 4 returns [ThinkChunk, TextChunk, ...] when reasoning; keep only the answer text."""
    if content is None or isinstance(content, str):
        return content or ""
    return "".join(getattr(c, "text", "") for c in content if getattr(c, "type", "") == "text")


@observe(as_type="generation", name="mistral.chat")
def _chat(
    messages: list,
    tools: list | None = None,
    json_mode: bool = False,
    model: str | None = None,
    prompt: Any = None,
    reasoning_effort: str | None = None,
):
    model = model or settings.agent_model
    lf = get_client()
    params: dict[str, Any] = {"temperature": 0.2}
    if reasoning_effort:
        params["reasoning_effort"] = reasoning_effort
    lf.update_current_generation(
        input=messages,
        model=model,
        model_parameters=params,
        # links this call to the Langfuse prompt version (skipped when running on the in-code fallback)
        prompt=prompt if prompt is not None and not prompt.is_fallback else None,
    )
    kwargs: dict[str, Any] = {"model": model, "messages": messages, **params}
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    res = Mistral(api_key=settings.mistral_api_key).chat.complete(**kwargs)
    msg = res.choices[0].message
    calls = [{"name": c.function.name, "arguments": c.function.arguments} for c in (msg.tool_calls or [])]
    n_in, n_out = res.usage.prompt_tokens or 0, res.usage.completion_tokens or 0
    p_in, p_out = price_per_mtok(model)
    c_in, c_out = n_in * p_in / 1e6, n_out * p_out / 1e6
    if (acc := _COST.get()) is not None:
        acc["usd"] += c_in + c_out
        acc["tokens"] += n_in + n_out
        acc["calls"] += 1
    lf.update_current_generation(
        output={"content": _text(msg.content), "tool_calls": calls} if calls else _text(msg.content),
        usage_details={"input": n_in, "output": n_out},
        # Langfuse has no price for mistral-large-4-0; send cost explicitly so runs aren't $0.
        cost_details={"input": c_in, "output": c_out, "total": c_in + c_out},
    )
    return msg


def _plain(x: object) -> str:
    """Strip dash tics from model copy."""
    return str(x).replace(" — ", ", ").replace("—", ", ").replace("–", "-")


def _normalise(a: dict) -> dict:
    amt = a.get("amount_usd")
    try:
        amt = float(amt) if amt is not None else None
    except TypeError, ValueError:
        amt = None
    kind = str(a.get("kind")) if a.get("kind") in KINDS else "other"
    risk = _risk(kind, amt)
    return {
        "id": str(uuid.uuid4()),
        "action": _plain(a.get("action", "")),
        "rationale": _plain(a.get("rationale", "")),
        "risk_if_ignored": _plain(a.get("risk_if_ignored", "")),
        "amount_usd": amt,
        "kind": kind,
        "risk": risk,
        # stop and ask before anything that commits money; info-only actions just inform
        "needs_approval": risk != "low",
    }


def _risk(kind: str, amt: float | None) -> str:
    if kind == "buy_ahead" or (amt or 0) >= HIGH_RISK_USD:
        return "high"
    if kind == "other" and (amt or 0) < LOW_RISK_USD:
        return "low"
    return "medium"


def _run_tool(name: str, args: dict, proposals: list[dict]) -> str:
    @observe(name=f"tool.{name}", as_type="tool")
    def _call(**kw):
        try:
            if name == "get_budget":
                return _tool_get_budget(kw["state"], kw["drug"], int(kw.get("horizon", 2)))
            if name == "get_price_jumps":
                return _tool_get_price_jumps(kw.get("state", ""))
            if name == "query_clickhouse":
                return _tool_query_clickhouse(kw["sql"])
            if name == "propose_action":
                proposals.append(_normalise(kw))
                return json.dumps({"status": "proposed (pending human approval)", "n": len(proposals)})
            raise ValueError(f"unknown tool {name}")
        except Exception as e:  # noqa: BLE001 - surface errors to the model, and flag them in Langfuse
            get_client().update_current_span(level="ERROR", status_message=str(e)[:300])
            return json.dumps({"error": str(e)[:300]})

    return _call(**args)


def _tool_loop(state: str, drug: str, horizon: int, context: str) -> list[dict]:
    proposals: list[dict] = []
    user = f"State: {state}. Drug: {drug}. Horizon: next {horizon} quarters."
    if as_of := _AS_OF.get():
        user += f" Today is {as_of}: plan as of that date."
    if context:
        user += f"\nContext: {context}"
    p = obs.prompt(PROMPT_AGENT, SYSTEM)
    messages: list = [{"role": "system", "content": p.prompt}, {"role": "user", "content": user}]
    for _ in range(MAX_ROUNDS):
        msg = _chat(messages, tools=TOOLS, prompt=p, reasoning_effort=settings.agent_reasoning_effort)
        if not msg.tool_calls:
            break
        messages.append(msg)
        for tc in msg.tool_calls:
            raw = tc.function.arguments
            args = json.loads(raw) if isinstance(raw, str) else dict(raw or {})
            if tc.function.name == "get_budget":
                args.setdefault("state", state)
                args.setdefault("horizon", horizon)
            result = _run_tool(tc.function.name, args, proposals)
            messages.append({"role": "tool", "name": tc.function.name, "content": result, "tool_call_id": tc.id})
    return proposals[:4]


FALLBACK_SYSTEM = (
    SYSTEM.split("Rules:")[0]
    + """Reason on the q10-q90 band (budget at q50, reserve to q90), cite numbers,
propose 2-4 actions, never claim execution. Every rationale names "q50 $X" and "q90 $Y".
If the budget's backtest.budget_at is "q90", set the base budget at the q90 total and say why.
Write plainly: short sentences, no em or en dashes, no emoji, no filler. Respond with JSON:
{"actions": [{"action": str, "rationale": str, "risk_if_ignored": str,
"amount_usd": number, "kind": "budget"|"buy_ahead"|"other"}]}"""
)


@observe(name="agent.fallback_single_shot", as_type="chain")
def _single_shot(state: str, drug: str, horizon: int, context: str) -> list[dict]:
    budget = _run_tool("get_budget", {"state": state, "drug": drug, "horizon": horizon}, [])
    jumps = _run_tool("get_price_jumps", {"state": state}, [])
    user = f"State: {state}. Drug: {drug}.\nContext: {context}\n\nBudget forecast:\n{budget}\n\nPrice jumps:\n{jumps}"
    p = obs.prompt(PROMPT_FALLBACK, FALLBACK_SYSTEM)
    msg = _chat(
        [{"role": "system", "content": p.prompt}, {"role": "user", "content": user}],
        json_mode=True,
        prompt=p,
        reasoning_effort=settings.agent_reasoning_effort,
    )
    return [_normalise(a) for a in json.loads(_text(msg.content)).get("actions", [])][:4]


@observe(name="agent.fallback_offline_rules", as_type="chain")
def _offline_rules(state: str, drug: str, horizon: int, error: str) -> list[dict]:
    """LAST RESORT when the Mistral API is unreachable: deterministic band rules, labelled."""
    b = json.loads(_run_tool("get_budget", {"state": state, "drug": drug, "horizon": horizon}, []))
    t = b.get("total_usd", {})
    q10, q50, q90 = (float(t.get(k, 0)) for k in ("q10", "q50", "q90"))
    tag = f"Offline rules, Mistral unavailable: {error[:80]}. "
    out = [
        {
            "action": f"Set {state} {drug} budget for next {horizon} quarters at the median: ${q50:,.0f}",
            "rationale": tag + f"Timestral q50 total ${q50:,.0f} (80% range ${q10:,.0f} to ${q90:,.0f}).",
            "risk_if_ignored": "Budget not anchored to forecast; over- or under-allocation.",
            "amount_usd": q50,
            "kind": "budget",
        },
        {
            "action": f"Hold a contingency reserve of ${q90 - q50:,.0f} (q90 − q50)",
            "rationale": tag + f"Covers demand up to the q90 of ${q90:,.0f}.",
            "risk_if_ignored": f"1-in-10 chance of a shortfall of up to ${q90 - q50:,.0f}.",
            "amount_usd": q90 - q50,
            "kind": "budget",
        },
    ]
    return [_normalise(a) for a in out]


# --- critic (second role, reviews before the human) ---

BACKTEST_CSV = Path(__file__).resolve().parents[2] / "docs" / "results" / "backtest_series.csv"
_Q50 = re.compile(r"\bq50\b|median", re.I)
_Q90 = re.compile(r"\bq90\b|90th|upper (?:bound|band)", re.I)
AMOUNT_TOL = 0.02  # an amount "matches" if within 2% of a figure derivable from get_budget


@cache
def _backtest_table() -> dict[str, dict]:
    try:
        with BACKTEST_CSV.open() as f:
            return {r["series_id"]: r for r in csv.DictReader(f)}
    except OSError:
        return {}


def backtest_record(state: str, drug: str) -> dict | None:
    """Held-out MASE and q10-q90 coverage for this series, from docs/results (backtest_report.py)."""
    r = _backtest_table().get(f"rx:{state}:{drug}")
    if not r:
        return None
    return {"mase": float(r["timestral"]), "mase_naive": float(r["naive"]), "coverage_80": float(r["coverage_80"])}


def backtest_guidance(state: str, drug: str) -> dict:
    """What the held-out backtest says about trusting the median for this series.

    budget_at = "q90" when seasonal naive beat Timestral, the 80% band ran narrow (< 70% coverage),
    or the drug is strongly seasonal (flu) with no backtest on record. Otherwise "q50".
    """
    bt = backtest_record(state, drug)
    seasonal = any(h in drug.upper() for h in SEASONAL_HINTS)
    if bt is None:
        why = "seasonal flu drug, naive beat Timestral on flu in the backtest" if seasonal else "no backtest"
        return {"available": False, "budget_at": "q90" if seasonal else "q50", "why": why}
    naive_wins = bt["mase"] > bt["mase_naive"]
    narrow = bt["coverage_80"] < 0.7
    why = (
        f"seasonal naive beat Timestral (MASE {bt['mase']:.2f} vs {bt['mase_naive']:.2f})"
        if naive_wins
        else f"80% band covered only {bt['coverage_80']:.0%}"
        if narrow
        else f"Timestral beat naive (MASE {bt['mase']:.2f} vs {bt['mase_naive']:.2f}), band calibrated"
    )
    budget_at = "q90" if naive_wins or narrow else "q50"
    return {"available": True, **bt, "naive_wins": naive_wins, "budget_at": budget_at, "why": why}


def _budget_figures(budget: dict) -> dict[str, float]:
    """Every dollar figure an action could legitimately quote from get_budget."""
    t = {k: float(v) for k, v in budget.get("total_usd", {}).items()}
    figs = {f"total {k}": v for k, v in t.items()}
    if {"q50", "q90"} <= t.keys():
        figs["reserve q90-q50"] = t["q90"] - t["q50"]
    if {"q10", "q50"} <= t.keys():
        figs["downside q50-q10"] = t["q50"] - t["q10"]
    for qtr, row in budget.get("quarters", {}).items():
        for k in ("q10", "q50", "q90"):
            if k in row:
                figs[f"{qtr} {k}"] = float(row[k])
        if "q50" in row and "q90" in row:
            figs[f"{qtr} reserve"] = float(row["q90"]) - float(row["q50"])
    return figs


def _rule_checks(a: dict, figs: dict[str, float]) -> dict:
    text = f"{a['action']} {a['rationale']}"
    cites = bool(_Q50.search(text)) and bool(_Q90.search(text))
    amt, match = a.get("amount_usd"), None
    if a["kind"] == "budget" and amt and figs:
        best = min(figs.items(), key=lambda kv: abs(kv[1] - amt))
        match = abs(best[1] - amt) <= AMOUNT_TOL * max(abs(best[1]), 1.0)
        match_note = f"closest is {best[0]} ${best[1]:,.0f}"
    else:
        match_note = "Not a budget amount, so not checked against the forecast."
    issues = []
    if not cites:
        issues.append("Does not cite both q50 and q90.")
    if match is False:
        issues.append(f"${amt:,.0f} does not match the forecast ({match_note}).")
    return {"cites_range": cites, "amount_matches": match, "amount_note": match_note, "issues": issues}


CRITIC_SYSTEM = """You are a strict reviewer of Medicaid budget proposals written by another analyst.
For EACH proposal check, against the budget forecast JSON you are given:
1. It cites both the q50 (median) and q90 figures, and those numbers are correct.
2. amount_usd is consistent with the forecast (for budget actions) or with a clearly derived saving.
3. It does not overstate certainty given the backtest calibration (coverage_80 well below 0.8 =
   band too narrow, reserve should be larger; no backtest = say so).
4. If the backtest says budget at q90, the budget actions together reach the q90 total.
5. It does not claim anything was executed. Saying something was not executed, has not been
   ordered, or awaits approval is correct, not a violation.
Write plainly: short sentences, no em or en dashes, no emoji, no filler.
Respond with JSON: {"reviews": [{"index": int, "verdict": "pass"|"flag", "note": str (one sentence)}]}"""


@observe(name="agent.critic", as_type="evaluator")
def critique(state: str, drug: str, horizon: int, actions: list[dict]) -> list[dict]:
    """Attach a `critic` dict to each action. Never drops actions: the human decides."""
    try:
        budget = json.loads(_tool_get_budget(state, drug, horizon))
    except Exception:  # noqa: BLE001
        budget = {}
    figs = _budget_figures(budget)
    bt = backtest_record(state, drug)
    guide = budget.get("backtest") or backtest_guidance(state, drug)
    if bt is None:
        bt_note = "No backtest for this series, so the range is unverified."
    else:
        cov = bt["coverage_80"]
        bt_note = f"Backtest MASE {bt['mase']:.2f} vs naive {bt['mase_naive']:.2f}, 80% coverage {cov:.0%}"
    if guide.get("budget_at") == "q90":
        bt_note += f". Budget at q90 here: {guide.get('why')}."
    for a in actions:
        a["critic"] = {**_rule_checks(a, figs), "backtest": bt, "backtest_note": bt_note}
    # Run-level rule: where the median can't be trusted, the budget lines together must reach q90.
    q90_total = float(budget.get("total_usd", {}).get("q90", 0) or 0)
    budget_acts = [a for a in actions if a["kind"] == "budget" and a.get("amount_usd")]
    if guide.get("budget_at") == "q90" and q90_total and budget_acts:
        planned = sum(float(a["amount_usd"]) for a in budget_acts)
        if planned < (1 - AMOUNT_TOL) * q90_total:
            msg = (
                f"Budget lines add to ${planned:,.0f}, below the q90 ${q90_total:,.0f} "
                f"this series needs ({guide['why']})."
            )
            for a in budget_acts:
                a["critic"]["issues"].append(msg)
    # A base already at q90 plus a q90 - q50 reserve counts the upside twice.
    reserve = figs.get("reserve q90-q50")
    if q90_total and reserve and any(float(a["amount_usd"]) >= (1 - AMOUNT_TOL) * q90_total for a in budget_acts):
        for a in actions:
            amt = a.get("amount_usd") or 0
            if amt and abs(amt - reserve) <= AMOUNT_TOL * reserve:
                a["critic"]["issues"].append(
                    f"Reserve ${amt:,.0f} (q90 - q50) sits on top of a base already at q90: counts the upside twice."
                )

    llm = {}
    try:
        keys = ("action", "rationale", "amount_usd", "kind")
        payload = [{"index": i, **{k: a[k] for k in keys}} for i, a in enumerate(actions)]
        user = f"Budget forecast:\n{json.dumps(budget)}\n\nBacktest: {bt_note}\n\nProposals:\n{json.dumps(payload)}"
        p = obs.prompt(PROMPT_CRITIC, CRITIC_SYSTEM)
        msg = _chat(
            [{"role": "system", "content": p.prompt}, {"role": "user", "content": user}],
            json_mode=True,
            model=settings.critic_model,
            prompt=p,
        )
        llm = {int(r["index"]): r for r in json.loads(_text(msg.content)).get("reviews", [])}
    except Exception as e:  # noqa: BLE001 - rule checks still stand
        get_client().update_current_span(level="WARNING", status_message=f"critic LLM failed: {str(e)[:250]}")
    for i, a in enumerate(actions):
        c = a["critic"]
        r = llm.get(i, {})
        c["note"] = _plain(r.get("note", ""))
        c["verdict"] = "flag" if c["issues"] or r.get("verdict") == "flag" else "pass"
    get_client().update_current_span(output=[{"action": a["action"], **a["critic"]} for a in actions])
    return actions


REVISE_SYSTEM = """You are Pharmacast, a Medicaid pharmacy budget analyst. A reviewer flagged some of
your proposals. Return the full revised set of 2-4 proposals: keep the ones that passed unchanged,
fix the flagged ones using the reviewer's issues and the budget forecast, drop one only if it cannot
be fixed. Every rationale names "q50 $X" and "q90 $Y" with the exact forecast figures. If the
budget's backtest.budget_at is "q90", the budget lines together reach the q90 total, with no
q90 - q50 reserve on top of a q90 base. Never claim anything was executed.
Write plainly: short sentences, no em or en dashes, no emoji.
Respond with JSON: {"actions": [{"action": str, "rationale": str, "risk_if_ignored": str,
"amount_usd": number, "kind": "budget"|"buy_ahead"|"other"}]}"""


@observe(name="agent.revise", as_type="agent")
def revise(state: str, drug: str, horizon: int, actions: list[dict]) -> list[dict]:
    """Handoff critic -> proposer: Large 4 fixes the flagged proposals, once."""
    budget = _tool_get_budget(state, drug, horizon)
    keys = ("action", "rationale", "risk_if_ignored", "amount_usd", "kind")
    payload = [
        {
            "index": i,
            **{k: a[k] for k in keys},
            "review": a["critic"]["verdict"],
            "issues": a["critic"]["issues"] + ([a["critic"]["note"]] if a["critic"].get("note") else []),
        }
        for i, a in enumerate(actions)
    ]
    user = f"State: {state}. Drug: {drug}.\n\nBudget forecast:\n{budget}\n\nReviewed proposals:\n{json.dumps(payload)}"
    p = obs.prompt(PROMPT_REVISE, REVISE_SYSTEM)
    msg = _chat(
        [{"role": "system", "content": p.prompt}, {"role": "user", "content": user}],
        json_mode=True,
        prompt=p,
        reasoning_effort=settings.agent_reasoning_effort,
    )
    out = [_normalise(a) for a in json.loads(_text(msg.content)).get("actions", [])][:4]
    get_client().update_current_span(output=out)
    return out


def run_metrics(actions: list[dict]) -> dict[str, float]:
    """Online eval of one run. Same numbers feed live trace scores and offline experiments."""
    m: dict[str, float] = {"n_proposals": float(len(actions))}
    if not actions:
        return m
    crit = [a.get("critic", {}) for a in actions]
    m["cites_range"] = sum(bool(c.get("cites_range")) for c in crit) / len(crit)
    checked = [c["amount_matches"] for c in crit if c.get("amount_matches") is not None]
    if checked:
        m["amounts_match"] = sum(checked) / len(checked)
    m["critic_pass_rate"] = sum(c.get("verdict") == "pass" for c in crit) / len(crit)
    if bt := crit[0].get("backtest"):
        m["backtest_mase"] = bt["mase"]
        m["backtest_coverage_80"] = bt["coverage_80"]
    return m


def _score_run(actions: list[dict], mode: str, first_pass: float | None, revised: bool, cost: dict) -> None:
    """Langfuse scores on the current trace: the eval that runs on every agent call."""
    for name, value in run_metrics(actions).items():
        obs.score_trace(name, value)
    obs.score_trace("agent_mode", mode)
    if first_pass is not None:
        obs.score_trace("critic_pass_rate_first", first_pass, comment="before the revise step")
    obs.score_trace("revised", float(revised))
    obs.score_trace("cost_usd", round(cost["usd"], 5), comment=f"{cost['calls']} LLM calls, {cost['tokens']} tokens")


def _log_proposed(run_id: str, actions: list[dict], trace_url: str) -> None:
    """Audit log: write every proposal as 'proposed' now, so ignored ones are visible too."""
    try:
        from . import db

        for a in actions:
            db.record_decision(
                a["id"],
                run_id,
                a["action"],
                a["rationale"],
                "proposed",
                "agent",
                trace_url=trace_url,
                payload=json.dumps(a, default=str),
            )
    except Exception as e:  # noqa: BLE001 - never break the demo on a write failure
        print(f"log proposed failed: {e}")
        get_client().update_current_span(level="WARNING", status_message=f"decisions write failed: {str(e)[:200]}")


@observe(name="agent.propose", as_type="agent")
def propose(
    state: str,
    drug: str,
    horizon: int = 2,
    context: str = "",
    user_id: str = "demo-user",
    log: bool = True,
    as_of: str | None = None,
) -> tuple[str, list[dict], str]:
    """Return (run_id, actions, trace_url). Actions are proposals awaiting human approval.

    Each action carries `trace_id` so the human verdict can be scored on this run later.
    `log=False` skips the decisions table (offline experiments must not pollute the audit log).
    `as_of` replays a past decision (forecast history cut at that date) so `realized.py` can score
    it against what happened. NADAC price jumps and the SQL tool are not cut, so replays are tagged.
    """
    run_id = str(uuid.uuid4())
    lf = get_client()
    token = _AS_OF.set(as_of)
    cost = {"usd": 0.0, "tokens": 0, "calls": 0}
    cost_token = _COST.set(cost)
    tags = ["pharmacast", state, f"effort:{settings.agent_reasoning_effort}"] + (["replay"] if as_of else [])
    try:
        with propagate_attributes(
            trace_name="pharmacast.propose",
            user_id=user_id,
            session_id=run_id,
            version=settings.agent_model,
            tags=tags,
            metadata={"run_id": run_id, "state": state, "drug": drug, "as_of": as_of or "live"},
        ):
            lf.update_current_span(
                input={"state": state, "drug": drug, "horizon": horizon, "context": context, "as_of": as_of}
            )
            mode, errors = "tool_loop", []
            try:
                actions = _tool_loop(state, drug, horizon, context)
            except Exception as e:  # noqa: BLE001
                errors.append(f"tool_loop: {str(e)[:200]}")
                actions = []
            if len(actions) < 1:
                mode = "single_shot"
                if not errors:
                    errors.append("tool_loop returned no proposals")
                try:
                    actions = _single_shot(state, drug, horizon, context)
                except Exception as e:  # noqa: BLE001 - demo must not crash
                    mode = "offline_rules"
                    errors.append(f"single_shot: {str(e)[:200]}")
                    actions = _offline_rules(state, drug, horizon, str(e))
            if mode != "tool_loop":  # a degraded run must not look healthy in Langfuse
                lf.update_current_span(
                    level="ERROR" if mode == "offline_rules" else "WARNING",
                    status_message=f"fell back to {mode}: " + "; ".join(errors),
                )
            actions = critique(state, drug, horizon, actions)
            first_pass = run_metrics(actions).get("critic_pass_rate")
            revised = False
            if mode != "offline_rules" and any(a["critic"]["verdict"] == "flag" for a in actions):
                try:
                    fixed = revise(state, drug, horizon, actions)
                    if fixed:
                        actions, revised = critique(state, drug, horizon, fixed), True
                except Exception as e:  # noqa: BLE001 - keep the reviewed first draft
                    lf.update_current_span(level="WARNING", status_message=f"revise failed: {str(e)[:200]}")
            trace_id = lf.get_current_trace_id() or ""
            run_cost = {**cost, "usd": round(cost["usd"], 5)}
            for a in actions:
                a["trace_id"] = trace_id
                a["revised"] = revised
                a["run_cost"] = run_cost
                a["mode"] = mode
            try:
                _score_run(actions, mode, first_pass, revised, cost)
            except Exception as e:  # noqa: BLE001
                lf.update_current_span(level="WARNING", status_message=f"scoring failed: {str(e)[:200]}")
            lf.update_current_span(output=actions, metadata={"mode": mode, "revised": revised, "cost": run_cost})
            if settings.public_traces:
                lf.set_current_trace_as_public()
    finally:
        _AS_OF.reset(token)
        _COST.reset(cost_token)
    try:
        trace_url = lf.get_trace_url() or ""
    except Exception:  # noqa: BLE001
        trace_url = ""
    if log:
        _log_proposed(run_id, actions, trace_url)
    lf.flush()
    return run_id, actions, trace_url


# --- human gate and (mock) execution, recorded on the run's own trace ---

MOCK_EFFECT = {
    "budget": "Budget line drafted in the planning sheet (mock, nothing sent).",
    "buy_ahead": "Purchase order drafted for review by procurement (mock, nothing sent).",
    "other": "Task logged for the pharmacy team (mock, nothing sent).",
}


def apply_verdict(action: dict, verdict: str, run_id: str, who: str, trace_url: str = "") -> list[str]:
    """Record a human approve/reject on the agent's trace; execute (mocked) only if approved.

    Returns warnings (empty when every write worked). Nothing real is touched: the executor
    writes an 'executed' audit row describing what it would do.
    """
    from . import db

    warnings: list[str] = []
    tid = action.get("trace_id") or None
    ctx = TraceContext(trace_id=tid) if tid else None
    lf = get_client()
    with lf.start_as_current_observation(
        name="human.verdict",
        as_type="guardrail",
        trace_context=ctx,
        input={"action": action.get("action"), "risk": action.get("risk"), "amount_usd": action.get("amount_usd")},
        output={"verdict": verdict, "by": who},
    ):
        try:
            db.record_decision(
                action["id"], run_id, action.get("action", ""), action.get("rationale", ""), verdict, who, trace_url
            )
        except Exception as e:  # noqa: BLE001
            warnings.append(f"Not logged to ClickHouse: {e}")
        try:
            obs.record_human_verdict(action, verdict, who)
        except Exception as e:  # noqa: BLE001
            warnings.append(f"Not scored in Langfuse: {e}")
        if verdict == "approved":
            effect = MOCK_EFFECT.get(action.get("kind", "other"), MOCK_EFFECT["other"])
            with lf.start_as_current_observation(
                name="executor.mock", as_type="tool", input={"action": action.get("action")}, output=effect
            ):
                try:
                    db.record_decision(
                        action["id"], run_id, action.get("action", ""), effect, "executed", "executor (mock)", trace_url
                    )
                    action["effect"] = effect
                except Exception as e:  # noqa: BLE001
                    warnings.append(f"Execution not logged: {e}")
    lf.flush()
    return warnings


if __name__ == "__main__":
    rid, acts, url = propose("TX", "LANTUS SOL", context="Q1 budget planning; insulin.")
    print(f"run_id: {rid}")
    for a in acts:
        amt = f"${a['amount_usd']:,.0f}" if a["amount_usd"] is not None else "-"
        print(f"\n[{a['kind']}, {a['risk']} risk] {a['action']}  ({amt})")
        print(f"  why: {a['rationale']}\n  risk: {a['risk_if_ignored']}")
        c = a.get("critic", {})
        print(f"  critic: {c.get('verdict')} {c.get('issues')} {c.get('note')}\n  {c.get('backtest_note')}")
    print(f"\nrevised: {acts[0].get('revised') if acts else None}, cost: {acts[0].get('run_cost') if acts else None}")
    print(f"trace: {url}")
