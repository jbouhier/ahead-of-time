"""Drug budgets: Timestral rx forecast x price per rx = forecast Medicaid spend.

Pricing method (chosen for robustness):
- price_per_rx: sdud fallback = sum(total_amount_reimbursed) / sum(number_of_prescriptions)
  for the state x drug over its last 4 reported quarters (what Medicaid actually paid per rx,
  dispensing fees and all). Avoids the NDC->units->NADAC mapping per drug name.
- price_jumps: NADAC weekly snapshots (per-unit acquisition cost), latest snapshot vs the one
  `weeks` earlier, joined by 11-digit NDC to sdud (same format) for state exposure.
"""

from functools import cache
from uuid import uuid4

import pandas as pd
from langfuse import get_client, observe

from . import db
from .forecast import forecast_series


def _q(sql: str, **params) -> list[tuple]:
    return db.client().query(sql, parameters=params).result_rows


@cache
def list_states() -> list[str]:
    rows = _q(
        "SELECT DISTINCT splitByChar(':', series_id)[2] AS s FROM series WHERE startsWith(series_id, 'rx:') ORDER BY s"
    )
    return [r[0] for r in rows]


@cache
def list_drugs(state: str) -> list[str]:
    """Drugs with an rx: series in `state`, by last-year prescription volume (desc)."""
    rows = _q(
        """
        SELECT substring(series_id, length({p:String}) + 1) AS drug, sum(value) AS v
        FROM series
        WHERE startsWith(series_id, {p:String})
          AND ts > (SELECT max(ts) FROM series WHERE startsWith(series_id, {p:String})) - INTERVAL 1 YEAR
        GROUP BY drug ORDER BY v DESC
        """,
        p=f"rx:{state}:",
    )
    return [r[0] for r in rows]


@cache
def price_per_rx(state: str, drug: str, as_of: str | None = None) -> float:
    """$ paid per prescription, last 4 reported quarters (before `as_of`) for this state x drug."""
    rows = _q(
        """
        WITH d AS (
            SELECT year, quarter, total_amount_reimbursed AS amt, number_of_prescriptions AS rx
            FROM sdud
            WHERE state = {s:String} AND upper(trim(product_name)) = {d:String}
              AND number_of_prescriptions > 0 AND total_amount_reimbursed IS NOT NULL
              AND makeDate(year, (quarter - 1) * 3 + 1, 1) < {asof:Date}
        ),
        last4 AS (SELECT year, quarter FROM d GROUP BY year, quarter ORDER BY year DESC, quarter DESC LIMIT 4)
        SELECT sum(amt) / sum(rx) FROM d WHERE (year, quarter) IN (SELECT year, quarter FROM last4)
        """,
        s=state,
        d=drug,
        asof=as_of or "2100-01-01",
    )
    v = rows[0][0] if rows else None
    return float(v) if v is not None and v == v else 0.0


@observe(name="budget.budget_for")
def budget_for(state: str, drug: str, horizon: int = 2, as_of: str | None = None) -> pd.DataFrame:
    """Forecast quarterly prescriptions (Timestral) and multiply by $/rx -> USD quantiles.

    `as_of` (YYYY-MM-DD) replays a past decision: only quarters before it are visible.
    """
    sid = f"rx:{state}:{drug}"
    hist = db.load_series(sid)
    if as_of:
        hist = hist[pd.to_datetime(hist["ts"]) < pd.Timestamp(as_of)]
    if hist.empty:
        raise ValueError(f"no series {sid!r}" + (f" before {as_of}" if as_of else ""))
    y = pd.Series(hist["value"].to_numpy(), index=pd.DatetimeIndex(hist["ts"]))
    fc = forecast_series(y, horizon, levels=(0.1, 0.25, 0.5, 0.75, 0.9)).clip(lower=0)
    try:
        db.save_forecast(f"budget-{uuid4().hex[:8]}", sid, fc, trace_id=get_client().get_current_trace_id() or "")
    except Exception as e:  # never break the demo on a write failure
        print(f"save_forecast failed: {e}")
    price = price_per_rx(state, drug, as_of)
    out = pd.DataFrame(index=fc.index)
    for q in ("q10", "q25", "q50", "q75", "q90"):
        out[f"rx_{q}"] = fc[q]
    for q in ("q10", "q25", "q50", "q75", "q90"):
        out[q] = fc[q] * price
    out["price_per_rx"] = price
    return out


@observe(name="budget.price_jumps")
def price_jumps(state: str | None = None, weeks: int = 8, min_pct: float = 10.0, limit: int = 10) -> list[dict]:
    """NADAC per-unit price increases between the latest snapshot and the one `weeks` earlier.

    With `state`, keep only NDCs that state reimbursed in its last 4 reported quarters and rank by
    $ exposure = (new - old) * annual units reimbursed; otherwise rank by pct.
    """
    sql = """
    WITH n AS (
        SELECT ndc, any(ndc_description) AS drug, toDate(parseDateTime(as_of_date, '%m/%d/%Y')) AS asof,
               max(nadac_per_unit) AS price,
               argMax(effective_date, toDate(parseDateTime(effective_date, '%m/%d/%Y'))) AS eff
        FROM nadac GROUP BY ndc, asof
    ),
    latest AS (SELECT max(asof) AS m FROM n),
    base AS (SELECT max(asof) AS b FROM n WHERE asof <= (SELECT m FROM latest) - toIntervalWeek({w:UInt32})),
    j AS (
        SELECT cur.ndc AS ndc, cur.drug AS drug, old.price AS old, cur.price AS new,
               (cur.price / old.price - 1) * 100 AS pct, cur.eff AS effective_date
        FROM (SELECT * FROM n WHERE asof = (SELECT m FROM latest)) AS cur
        INNER JOIN (SELECT * FROM n WHERE asof = (SELECT b FROM base)) AS old USING ndc
        WHERE old.price > 0 AND cur.price / old.price - 1 >= {p:Float64} / 100
    )
    """
    if state is None:
        sql += """
        SELECT drug, ndc, old, new, pct, effective_date, 0.0 AS exposure
        FROM j ORDER BY pct DESC LIMIT {n:UInt32}
        """
    else:
        sql += """
        , u AS (
            SELECT ndc, sum(units_reimbursed) AS units FROM sdud
            WHERE state = {s:String} AND (year, quarter) IN (
                SELECT year, quarter FROM sdud WHERE state = {s:String}
                GROUP BY year, quarter ORDER BY year DESC, quarter DESC LIMIT 4)
              AND ndc IN (SELECT ndc FROM j)
            GROUP BY ndc HAVING units > 0
        )
        SELECT j.drug, j.ndc, j.old, j.new, j.pct, j.effective_date, (j.new - j.old) * u.units AS exposure
        FROM j INNER JOIN u ON j.ndc = u.ndc ORDER BY exposure DESC LIMIT {n:UInt32}
        """
    rows = _q(sql, w=weeks, p=min_pct, n=limit, s=state or "")
    keys = ("drug", "ndc", "old", "new", "pct", "effective_date", "exposure")
    out = []
    for r in rows:
        d = dict(zip(keys, r, strict=True))
        d["old"], d["new"] = round(float(d["old"]), 5), round(float(d["new"]), 5)
        d["pct"], d["exposure"] = round(float(d["pct"]), 1), round(float(d["exposure"]), 2)
        out.append(d)
    return out


PORTFOLIO_SQL = """
WITH
    (SELECT argMax(run_id, created_at) FROM forecasts WHERE startsWith(run_id, 'batch-')) AS run,
    f AS (
        SELECT substring(series_id, length({p:String}) + 1) AS drug,
               sum(q10) AS rx_q10, sum(q50) AS rx_q50, sum(q90) AS rx_q90
        FROM forecasts WHERE run_id = run AND startsWith(series_id, {p:String})
        GROUP BY series_id
    ),
    last4 AS (
        SELECT year, quarter FROM sdud WHERE state = {s:String}
        GROUP BY year, quarter ORDER BY year DESC, quarter DESC LIMIT 4
    ),
    price AS (
        SELECT upper(trim(product_name)) AS drug, sum(total_amount_reimbursed) / sum(number_of_prescriptions) AS ppr
        FROM sdud
        WHERE state = {s:String} AND (year, quarter) IN (SELECT year, quarter FROM last4)
          AND number_of_prescriptions > 0 AND total_amount_reimbursed IS NOT NULL
        GROUP BY drug
    ),
    bt AS (
        SELECT substring(series_id, length({p:String}) + 1) AS drug, argMax(mase, created_at) AS mase,
               argMax(mase_naive, created_at) AS mase_naive, argMax(coverage_80, created_at) AS coverage_80
        FROM backtest WHERE startsWith(series_id, {p:String}) GROUP BY series_id
    )
SELECT f.drug AS drug, f.rx_q50 AS rx_q50, f.rx_q50 * price.ppr AS usd_q50, f.rx_q10 * price.ppr AS usd_q10,
       f.rx_q90 * price.ppr AS usd_q90, bt.mase, bt.mase_naive, bt.coverage_80,
       if(bt.mase > bt.mase_naive OR bt.coverage_80 < 0.7 OR match(f.drug, {flu:String}), 'q90', 'q50') AS budget_at,
       if(budget_at = 'q90', usd_q90, usd_q50) AS planned, run
FROM f
INNER JOIN price ON price.drug = f.drug
LEFT JOIN bt ON bt.drug = f.drug
ORDER BY planned DESC
"""


@observe(name="budget.state_portfolio")
def state_portfolio(state: str) -> pd.DataFrame:
    """Whole-state budget for the next quarters, from the stored batch forecasts (scripts/forecast_all.py).

    Per drug: Timestral rx x $/rx, and where to budget (q90 where seasonal naive beat Timestral in the
    held-out backtest, the band ran narrow, or the drug is a flu antiviral). All joins run in ClickHouse.
    Summing per-drug q90s overstates the state's q90 (drugs don't all spike together): an upper bound.
    """
    flu = "^(" + "|".join(("OSELTAMIVI", "TAMIFLU", "XOFLUZA", "RELENZA")) + ")"
    res = db.client().query(PORTFOLIO_SQL, parameters={"p": f"rx:{state}:", "s": state, "flu": flu})
    return pd.DataFrame(res.result_rows, columns=res.column_names)
