"""Score past runs against what actually happened: forecast -> decision -> outcome.

Every budget forecast is stored in `forecasts` with the Langfuse trace that made it. Once the
forecast quarters show up in `series`/`sdud`, this adds scores to that trace:

- realized_abs_pct_error: mean |actual - q50| / actual prescriptions (Timestral accuracy)
- realized_in_80: share of quarters where the actual fell inside q10-q90 (band honesty)
- budget_vs_actual: budget-kind amounts the run proposed (or the human approved, if any)
  / actual Medicaid spend over the same quarters. 1.0 is exact, < 1 means a shortfall.
- budget_covered: 1 if that budget covered actual spend.

Live runs have nothing to score until CMS publishes the next quarter. `--replay` re-runs the agent
as of a past date (history cut there) so the loop can be shown today:

    uv run python -m ahead_of_time.realized                     # score every run with actuals
    uv run python -m ahead_of_time.realized --replay TX "LANTUS SOL"

CMS reports late, so the newest quarter can be incomplete and look like an over-forecast.
"""

import argparse
import json

import pandas as pd
from langfuse import get_client

from . import db
from . import observability as obs

FORECASTS_SQL = """
SELECT f.trace_id AS trace_id, f.series_id AS series_id, s.ts AS ts,
       argMax(f.q10, f.created_at) AS q10, argMax(f.q50, f.created_at) AS q50,
       argMax(f.q90, f.created_at) AS q90, any(s.value) AS actual
FROM (
    -- snap to the quarter: rows saved before the UTC fix sit a few hours before the boundary
    SELECT *, toDateTime(toStartOfQuarter(addHours(ts, 12))) AS q FROM forecasts WHERE trace_id != ''
) AS f
INNER JOIN series AS s ON s.series_id = f.series_id AND s.ts = f.q
GROUP BY trace_id, series_id, ts
ORDER BY trace_id, ts
"""

# Latest status per action, with the payload from the 'proposed' row (verdict rows carry none).
ACTIONS_SQL = """
SELECT action_id, argMax(status, updated_at) AS status,
       argMaxIf(payload, updated_at, payload != '{}') AS payload
FROM decisions GROUP BY action_id
"""

SPEND_SQL = """
SELECT makeDate(year, (quarter - 1) * 3 + 1, 1) AS d, sum(total_amount_reimbursed) AS usd
FROM sdud WHERE state = {s:String} AND upper(trim(product_name)) = {d:String}
GROUP BY d
"""


def _actions_by_trace() -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for _, status, payload in db.client().query(ACTIONS_SQL).result_rows:
        try:
            a = json.loads(payload or "{}")
        except ValueError:
            continue
        if tid := a.get("trace_id"):
            out.setdefault(tid, []).append({**a, "status": status})
    return out


def _actual_spend(series_id: str, quarters: list[pd.Timestamp]) -> float | None:
    _, state, drug = series_id.split(":", 2)
    rows = db.client().query(SPEND_SQL, parameters={"s": state, "d": drug}).result_rows
    by_q = {pd.Timestamp(d): float(v or 0) for d, v in rows}
    if not all(q in by_q for q in quarters):
        return None
    return sum(by_q[q] for q in quarters)


def score_realized(trace_ids: set[str] | None = None, extra_actions: list[dict] | None = None) -> pd.DataFrame:
    """Score every trace whose forecast quarters have actuals. Idempotent (fixed score ids).

    `extra_actions`: proposals not in `decisions` (replays skip the audit log), keyed by their trace_id.
    """
    df = db.client().query_df(FORECASTS_SQL)
    if df.empty:
        return pd.DataFrame()
    if trace_ids is not None:
        df = df[df["trace_id"].isin(trace_ids)]
    actions = _actions_by_trace()
    for a in extra_actions or []:
        actions.setdefault(a.get("trace_id", ""), []).append({**a, "status": "proposed"})
    rows = []
    for (tid, sid), g in df.groupby(["trace_id", "series_id"]):
        actual = g["actual"].to_numpy(dtype=float)
        ape = float((abs(actual - g["q50"]) / actual.clip(min=1)).mean())
        in80 = float(((actual >= g["q10"]) & (actual <= g["q90"])).mean())
        quarters = ", ".join(pd.DatetimeIndex(g["ts"]).to_period("Q").strftime("%YQ%q"))
        meta, note = {"series_id": sid, "quarters": quarters}, f"{sid} {quarters}"
        obs.score(tid, "realized_abs_pct_error", ape, note, score_id=f"{tid}-realized-ape", metadata=meta)
        obs.score(tid, "realized_in_80", in80, note, score_id=f"{tid}-realized-in80", metadata=meta)
        row = {"trace_id": tid, "series_id": sid, "quarters": quarters, "abs_pct_error": ape, "in_80": in80}

        acts = [a for a in actions.get(tid, []) if a.get("kind") == "budget" and a.get("amount_usd")]
        approved = [a for a in acts if a["status"] in ("approved", "executed")]
        basis, chosen = ("approved", approved) if approved else ("proposed", acts)
        spend = _actual_spend(sid, list(pd.DatetimeIndex(g["ts"])))
        if chosen and spend:
            # Base budget plus reserve; actions are separate line items, so they add up.
            budget = sum(float(a["amount_usd"]) for a in chosen)
            ratio = budget / spend
            note = f"{basis} ${budget:,.0f} vs actual ${spend:,.0f} ({quarters})"
            m = {**meta, "basis": basis, "budget_usd": budget, "actual_usd": spend}
            obs.score(tid, "budget_vs_actual", ratio, note, score_id=f"{tid}-budget-vs-actual", metadata=m)
            obs.score(tid, "budget_covered", float(budget >= spend), note, score_id=f"{tid}-budget-covered", metadata=m)
            row |= {"basis": basis, "budget_usd": budget, "actual_usd": spend, "budget_vs_actual": ratio}
        rows.append(row)
    get_client().flush()
    return pd.DataFrame(rows)


def replay_as_of(series_id: str, horizon: int) -> str:
    """Cut date so the forecast's `horizon` quarters are the last ones with data."""
    last = pd.Timestamp(db.load_series(series_id)["ts"].max())
    return pd.date_range(end=last, periods=horizon, freq="QS")[0].strftime("%Y-%m-%d")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--replay", nargs=2, metavar=("STATE", "DRUG"), help="re-run the agent on a past cut first")
    p.add_argument("--horizon", type=int, default=2)
    p.add_argument("--as-of", help="replay cut, YYYY-MM-DD (default: so the horizon is the last quarters)")
    args = p.parse_args()

    only, extra = None, None
    if args.replay:
        from .agent import propose

        state, drug = args.replay
        as_of = args.as_of or replay_as_of(f"rx:{state}:{drug}", args.horizon)
        print(f"replay {state} {drug} as of {as_of}")
        # log=False: a replay is not a real proposal, keep it out of the decisions audit log
        _, extra, url = propose(state, drug, horizon=args.horizon, as_of=as_of, user_id="replay", log=False)
        print(f"trace: {url}")
        only = {a["trace_id"] for a in extra if a.get("trace_id")} or None
    res = score_realized(only, extra)
    if res.empty:
        print("nothing to score yet: no stored forecast has actuals")
    else:
        with pd.option_context("display.width", 200, "display.max_columns", 20):
            print(res.drop(columns=["trace_id"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
