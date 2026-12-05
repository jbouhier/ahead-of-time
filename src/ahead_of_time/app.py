"""Demo dashboard: Medicaid rx forecast (with band) → $ budget → agent proposals → human approve/reject.

Run: uv run streamlit run src/ahead_of_time/app.py
"""

import hmac
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
from langfuse import get_client

from ahead_of_time import db
from ahead_of_time import observability as obs
from ahead_of_time.backtest import backtest
from ahead_of_time.config import settings
from ahead_of_time.forecast import forecast

# Teammates' modules may be mid-edit: import defensively, degrade gracefully.
try:
    from ahead_of_time import budget
except Exception as _e:  # noqa: BLE001
    budget = None
    BUDGET_ERR = str(_e)
else:
    BUDGET_ERR = ""
try:
    from ahead_of_time import agent
except Exception as _e:  # noqa: BLE001
    agent = None
    AGENT_ERR = str(_e)
else:
    AGENT_ERR = ""

LEVELS = (0.1, 0.25, 0.5, 0.75, 0.9)
QS = ("q10", "q25", "q50", "q75", "q90")
SEASON = 4  # quarterly data → yearly seasonality for the naive baseline
INSULIN_HINTS = ("LANTUS", "HUMALOG", "NOVOLOG", "INSULIN", "BASAGLAR", "TRESIBA", "LEVEMIR")

ASSETS = Path(__file__).parent / "assets"
st.set_page_config(page_title="Pharmacast", page_icon=ASSETS / "favicon.png", layout="wide")
st.logo(str(ASSETS / "logo.svg"), icon_image=str(ASSETS / "logo-icon.svg"), size="large")

# ---------- look ----------

INK, ACCENT, CORAL, MUTED, GRID = "#1B1F3B", "#5B3FA0", "#FF8A5B", "#8A8FA8", "#EEECF4"
FONT = "Inter, system-ui, sans-serif"

pio.templates["pharmacast"] = go.layout.Template(
    layout=dict(
        font=dict(family=FONT, color=INK, size=13),
        colorway=[ACCENT, CORAL, INK],
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hovermode="x unified",
        hoverlabel=dict(bgcolor="white", bordercolor=GRID, font=dict(family=FONT, color=INK)),
        xaxis=dict(showgrid=False, showline=False, ticks="", tickfont=dict(color=MUTED)),
        yaxis=dict(
            gridcolor=GRID, zeroline=False, showline=False, tickfont=dict(color=MUTED), title_font=dict(color=MUTED)
        ),
        legend=dict(orientation="h", y=1.08, x=0, bgcolor="rgba(0,0,0,0)", traceorder="normal"),
        margin=dict(l=10, r=10, t=40, b=10),
    )
)
pio.templates.default = "pharmacast"


def rgba(hex_: str, a: float) -> str:
    r, g, b = (int(hex_[i : i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r},{g},{b},{a})"


st.html(
    """<style>
    footer {visibility: hidden;}
    .block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1280px;}
    h1 {font-weight: 700; letter-spacing: -0.02em;}
    [data-testid="stMetricValue"] {
        font-size: 2rem; font-weight: 600; letter-spacing: -0.02em; font-variant-numeric: tabular-nums;
    }
    [data-testid="stMetricLabel"] p {color: #8A8FA8; font-weight: 500;}
    </style>"""
)


def band(fig: go.Figure, x, lo, hi, name: str, alpha: float, rank: int = 100) -> None:
    """Shaded quantile band between lo and hi."""
    fig.add_scatter(x=x, y=hi, line_width=0, showlegend=False, hoverinfo="skip", mode="lines")
    fig.add_scatter(
        x=x,
        y=lo,
        fill="tonexty",
        fillcolor=rgba(ACCENT, alpha),
        line_width=0,
        mode="lines",
        name=name,
        legendrank=rank,
        hoverinfo="skip",
    )


# Optional gate for a shared URL: set APP_PASSWORD in .env (empty = open).
if settings.app_password and not st.session_state.get("authed"):
    pw = st.text_input("Password", type="password")
    if pw and hmac.compare_digest(pw, settings.app_password):
        st.session_state.authed = True
        st.rerun()
    if pw:
        st.error("Wrong password")
    st.stop()


# ---------- helpers ----------


def usd(x: float) -> str:
    """$41.2M, $820K, $1.3B, $12.34."""
    if x is None or not np.isfinite(x):
        return "n/a"
    a = abs(x)
    for div, suf in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if a >= div:
            return f"${x / div:.1f}{suf}"
    return f"${x:,.2f}"


def usd_range(lo: float, hi: float) -> str:
    """$1.2M to 1.5M when both share a unit, else $820K to $1.1M."""
    a, b = usd(lo), usd(hi)
    return f"{a} to {b[1:]}" if a[-1] == b[-1] and a[-1] in "KMB" else f"{a} to {b}"


def quarter_label(ts) -> str:
    ts = pd.Timestamp(ts)
    return f"Q{ts.quarter} {ts.year}"


@st.cache_data(ttl=600, show_spinner=False)
def _ch_ping() -> bool:
    # Raises on failure: Streamlit does not cache exceptions, so an outage is retried on the next rerun.
    db.client().query("SELECT 1")
    return True


def ch_ok() -> bool:
    try:
        return _ch_ping()
    except Exception:  # noqa: BLE001
        return False


@st.cache_data(ttl=3600, show_spinner=False)
def _rx_ids() -> list[str]:
    q = "SELECT DISTINCT series_id FROM series WHERE startsWith(series_id, 'rx:') ORDER BY 1"
    return [r[0] for r in db.client().query(q).result_rows]


@st.cache_data(ttl=3600, show_spinner=False)
def states() -> list[str]:
    if budget is not None:
        try:
            return budget.list_states()
        except Exception:  # noqa: BLE001
            pass
    return sorted({s.split(":")[1] for s in _rx_ids()})


@st.cache_data(ttl=3600, show_spinner=False)
def drugs(state: str) -> list[str]:
    if budget is not None:
        try:
            return budget.list_drugs(state)
        except Exception:  # noqa: BLE001
            pass
    p = f"rx:{state}:"
    return sorted(s[len(p) :] for s in _rx_ids() if s.startswith(p))


@st.cache_data(ttl=3600, show_spinner=False)
def history(state: str, drug: str) -> pd.Series:
    df = db.load_series(f"rx:{state}:{drug}")
    return pd.Series(df["value"].to_numpy(dtype=float), index=pd.DatetimeIndex(df["ts"]), name="rx")


@st.cache_data(show_spinner=False)
def demo_series() -> pd.Series:
    """Synthetic quarterly rx series — fallback only when ClickHouse is unreachable."""
    n = 36
    t = np.arange(n)
    rng = np.random.default_rng(0)
    y = 50_000 + 8_000 * np.sin(2 * np.pi * t / 4) + 600 * t + rng.normal(0, 2_000, n)
    return pd.Series(y, index=pd.date_range("2018-01-01", periods=n, freq="QS"), name="rx")


def _future_index(y: pd.Series, horizon: int) -> pd.DatetimeIndex:
    return pd.date_range(y.index[-1], periods=horizon + 1, freq="QS")[1:]


@st.cache_data(ttl=3600, show_spinner="Forecasting")
def budget_table(state: str, drug: str, horizon: int, live: bool) -> tuple[pd.DataFrame, str]:
    """Future quarters × [rx_q10, rx_q50, rx_q90, q10, q50, q90 (USD), price_per_rx]. Returns (df, note)."""
    if live and budget is not None:
        try:
            out = budget.budget_for(state, drug, horizon)
            get_client().flush()
            return out, ""
        except Exception as e:  # noqa: BLE001
            note = f"budget.budget_for failed ({e}); using local forecast."
    else:
        note = "" if live else "Demo data (ClickHouse unreachable)."
    y = history(state, drug) if live else demo_series()
    fc = forecast(y.to_numpy(), horizon, levels=LEVELS).clip(lower=0)
    fc.index = _future_index(y, horizon)
    price = 0.0
    if live and budget is not None:
        try:
            price = float(budget.price_per_rx(state, drug))
        except Exception:  # noqa: BLE001
            price = 0.0
    if not live:
        price = 120.0
    out = pd.DataFrame(index=fc.index)
    for q in QS:
        out[f"rx_{q}"] = fc[q]
    for q in QS:
        out[q] = fc[q] * price
    out["price_per_rx"] = price
    get_client().flush()
    return out, note


@st.cache_data(ttl=3600, show_spinner="Checking prices")
def jumps(state: str) -> pd.DataFrame:
    rows = budget.price_jumps(state) if budget is not None else []
    return pd.DataFrame(rows)


@st.cache_data(ttl=3600, show_spinner="Backtesting")
def run_backtest(state: str, drug: str, horizon: int, live: bool) -> dict:
    y = history(state, drug) if live else demo_series()
    # need ≥ ~3 seasons of training before the first origin
    # 4 windows, as in docs/RESULTS.md, so the numbers match the slides
    windows = max(1, min(4, (len(y) - 3 * SEASON) // horizon))
    r = backtest(y, horizon, season=SEASON, windows=windows)
    get_client().flush()
    return r


def call_agent(state: str, drug: str, horizon: int, context: str) -> tuple[str, list[dict], str]:
    if agent is None:
        raise RuntimeError("agent module not importable")
    return agent.propose(state, drug, horizon=horizon, context=context)


# ---------- sidebar ----------

LIVE = ch_ok()

with st.sidebar:
    if LIVE:
        sts = states() or ["TX"]
        state = st.selectbox("State", sts, index=sts.index("TX") if "TX" in sts else 0)
        dr = drugs(state) or ["(none)"]
        default_drug = next((i for i, d in enumerate(dr) if any(h in d.upper() for h in INSULIN_HINTS)), 0)
        drug = st.selectbox("Drug", dr, index=default_drug)
    else:
        st.warning("ClickHouse is unreachable. Showing synthetic data.")
        state, drug = "DEMO", "DEMO DRUG"
    horizon = st.slider("Horizon (quarters)", 1, 4, 2)
    unit = st.radio("Chart in", ["Prescriptions", "US$"], horizontal=True)
    context = st.text_area(
        "Context",
        "Quarterly Medicaid pharmacy budget. Over-budget means a supplemental appropriation request; "
        "under-budget ties up funds. Buy-ahead is possible before announced price increases.",
    )

# If the selection changes, drop stale agent proposals.
sel = (state, drug, horizon)
if st.session_state.get("sel") != sel:
    st.session_state.sel = sel
    for k in ("actions", "run_id", "trace_url"):
        st.session_state.pop(k, None)

st.title("Pharmacast")
st.caption(f"{state}, {drug}, next {horizon} quarters")

# ---------- data ----------

try:
    y = history(state, drug) if LIVE else demo_series()
except Exception as e:  # noqa: BLE001
    st.error(f"Could not load series: {e}")
    st.stop()
if len(y) < 2 * SEASON:
    st.warning(f"Only {len(y)} quarters of history. Pick another drug.")
    st.stop()

bt, note = budget_table(state, drug, horizon, LIVE)
if note:
    st.info(note)

# ---------- metrics ----------

price = float(bt["price_per_rx"].iloc[0]) if len(bt) else 0.0
first = bt.iloc[0]
spend = (y.iloc[-8:] * price).round(0).tolist()
last_spend = spend[-1] if spend else 0.0
growth = (first["q50"] / last_spend - 1) if last_spend else None
c1, c2, c3, c4 = st.columns(4)
c1.metric(
    f"{quarter_label(bt.index[0])} budget",
    usd(first["q50"]),
    delta=f"{growth:+.1%} vs {quarter_label(y.index[-1])}" if growth is not None else None,
    delta_color="inverse",
    chart_data=spend + [round(float(first["q50"]))] if price else None,
    chart_type="area",
    border=True,
    height="stretch",
)
c2.metric(
    "80% range",
    usd_range(first["q10"], first["q90"]),
    delta=f"±{(first['q90'] - first['q10']) / 2 / first['q50']:.0%} around median" if first["q50"] else None,
    delta_color="off",
    delta_arrow="off",
    border=True,
    height="stretch",
)
c3.metric(
    f"Next {horizon} quarters",
    usd(bt["q50"].sum()),
    delta=f"up to {usd(bt['q90'].sum())} at q90",
    delta_color="off",
    delta_arrow="off",
    border=True,
    height="stretch",
)
c4.metric(
    "Price per Rx",
    usd(price) if price else "n/a",
    delta="Medicaid paid, last 4 quarters" if price else None,
    delta_color="off",
    delta_arrow="off",
    border=True,
    height="stretch",
)
if not price:
    st.caption("No price per Rx for this drug, so the budget shows $0. The prescription forecast still holds.")

# ---------- chart ----------

money = unit == "US$" and price > 0
k = price if money else 1.0
pre = "" if money else "rx_"
hist = y.iloc[-24:] * k
fx = list(hist.index[-1:]) + list(bt.index)
anchor = [hist.iloc[-1]]
hover = "$%{y:,.0f}" if money else "%{y:,.0f} Rx"
fig = go.Figure()
band(fig, fx, anchor + list(bt[f"{pre}q10"]), anchor + list(bt[f"{pre}q90"]), "80% range", 0.12, rank=4)
if f"{pre}q25" in bt:
    band(fig, fx, anchor + list(bt[f"{pre}q25"]), anchor + list(bt[f"{pre}q75"]), "50% range", 0.24, rank=3)
fig.add_scatter(
    x=hist.index,
    y=hist.values,
    name="History",
    legendrank=1,
    mode="lines",
    line=dict(color=INK, width=2),
    hovertemplate=hover,
)
fig.add_scatter(
    x=fx,
    y=anchor + list(bt[f"{pre}q50"]),
    name="Forecast",
    legendrank=2,
    mode="lines+markers",
    line=dict(color=ACCENT, width=2.5, dash="dot"),
    marker=dict(size=7, color=ACCENT),
    hovertemplate=hover,
)
fig.add_vline(x=hist.index[-1], line=dict(color=MUTED, width=1, dash="dot"))
fig.add_annotation(
    x=hist.index[-1],
    y=1,
    yref="paper",
    text="Forecast starts",
    showarrow=False,
    xanchor="left",
    xshift=6,
    font=dict(color=MUTED, size=12),
)
fig.update_layout(
    height=400,
    yaxis_title="US$ per quarter" if money else "Prescriptions per quarter",
    yaxis_tickprefix="$" if money else "",
    xaxis=dict(dtick="M6", tickformat="Q%q %Y"),
)
st.plotly_chart(fig, width="stretch")

with st.expander("Forecast table"):
    show = bt.copy()
    show.index = [quarter_label(t) for t in show.index]
    st.dataframe(
        show.style.format(
            {**{f"rx_{q}": "{:,.0f}" for q in QS if f"rx_{q}" in show}, **{q: usd for q in QS if q in show}}
        ).format(usd, subset=["price_per_rx"]),
        width="stretch",
    )

# ---------- tabs ----------

tab_act, tab_state, tab_jump, tab_bt, tab_obs = st.tabs(
    ["Proposals", "State budget", "Price jumps", "Backtest", "Observability"]
)


@st.cache_data(ttl=600, show_spinner="Summing the state in ClickHouse")
def portfolio(state: str) -> pd.DataFrame:
    return budget.state_portfolio(state) if budget is not None else pd.DataFrame()


with tab_state:
    if not LIVE or budget is None:
        st.info("State budget needs ClickHouse.")
    else:
        try:
            pf = portfolio(state)
        except Exception as e:  # noqa: BLE001
            pf = pd.DataFrame()
            st.warning(f"State budget failed: {e}")
        if pf.empty:
            st.info("No batch forecast yet. Run `just forecast-all`.")
        else:
            at90 = pf["budget_at"] == "q90"
            planned, median = pf["planned"].sum(), pf["usd_q50"].sum()
            s1, s2, s3 = st.columns(3)
            s1.metric(
                f"{state}, next 2 quarters, all drugs",
                usd(planned),
                delta=f"{len(pf):,} drugs",
                delta_color="off",
                delta_arrow="off",
                border=True,
                height="stretch",
            )
            s2.metric(
                "Median only",
                usd(median),
                delta=f"{usd(planned - median)} added where the median isn't trusted",
                delta_color="off",
                delta_arrow="off",
                border=True,
                height="stretch",
            )
            s3.metric(
                "Budgeted at q90",
                f"{int(at90.sum()):,} drugs",
                delta=f"{at90.mean():.0%} of drugs, {pf.loc[at90, 'planned'].sum() / planned:.0%} of the budget",
                delta_color="off",
                delta_arrow="off",
                border=True,
                height="stretch",
            )
            st.caption(
                "Every series forecast by Timestral in one batch and stored in ClickHouse; the join with prices and "
                "the held-out backtest runs in SQL. A drug is budgeted at q90 when seasonal naive beat Timestral, "
                "the 80% band ran narrow, or it is a flu antiviral. Per-drug q90s don't add up to a state q90 "
                f"(drugs don't all spike together): the all-q90 sum, {usd(pf['usd_q90'].sum())}, is an upper bound."
            )
            cols = ["drug", "budget_at", "planned", "usd_q10", "usd_q50", "usd_q90", "mase", "mase_naive"]
            fmt: dict = {c: usd for c in ("planned", "usd_q10", "usd_q50", "usd_q90")}
            fmt |= {"mase": "{:.2f}", "mase_naive": "{:.2f}"}
            st.dataframe(pf.head(50)[cols].style.format(fmt, na_rep="n/a"), width="stretch", hide_index=True)

with tab_jump:
    st.caption("NADAC unit cost, this week vs 8 weeks ago, ranked by exposure.")
    if not LIVE or budget is None:
        st.info(f"Price jumps unavailable: {BUDGET_ERR or 'no ClickHouse'}")
    else:
        try:
            pj = jumps(state)
            if pj.empty:
                st.write(f"No price jumps of 10% or more in {state}.")
            else:
                st.dataframe(
                    pj.style.format({"old": "${:.4f}", "new": "${:.4f}", "pct": "+{:.1f}%", "exposure": usd}),
                    width="stretch",
                    hide_index=True,
                )
        except Exception as e:  # noqa: BLE001
            st.warning(f"Price jumps failed: {e}")

with tab_act:
    if agent is None:
        st.info(f"Agent unavailable: {AGENT_ERR}")
    elif st.button("Ask the agent", type="primary"):
        with st.spinner("Thinking"):
            try:
                rid, acts, turl = call_agent(state, drug, horizon, context)
                st.session_state.run_id, st.session_state.actions, st.session_state.trace_url = rid, acts, turl
            except Exception as e:  # noqa: BLE001
                st.error(f"Agent failed: {e}")
            finally:
                get_client().flush()
    acts = st.session_state.get("actions", [])
    if acts:
        rc = acts[0].get("run_cost") or {}
        bits = []
        if acts[0].get("revised"):
            bits.append("Critic flagged the first draft, the agent revised it")
        if rc:
            calls, tokens, usd_ = rc.get("calls", 0), rc.get("tokens", 0), rc.get("usd", 0)
            bits.append(f"{calls} LLM calls, {tokens:,} tokens, ${usd_:.3f} this run")
            if n_ok := sum(a.get("status") == "approved" for a in acts):
                bits.append(f"${usd_ / n_ok:.3f} per approved decision")
        if bits:
            st.caption(". ".join(bits) + ".")
        # the same eval scores this run got in Langfuse
        assert agent is not None
        m = agent.run_metrics(acts)
        ev = [f"cites q50 and q90 {m.get('cites_range', 0):.0%}"]
        if "amounts_match" in m:
            ev.append(f"amounts match forecast {m['amounts_match']:.0%}")
        n_pass = sum((a.get("critic") or {}).get("verdict") == "pass" for a in acts)
        ev.append(f"critic passed {n_pass} of {len(acts)}")
        mode = acts[0].get("mode", "tool_loop")
        ev.append("tool loop" if mode == "tool_loop" else f"fallback: {mode.replace('_', ' ')}")
        st.caption("Scores: " + ", ".join(ev) + ".")
    if st.session_state.get("trace_url"):
        st.link_button("Trace", st.session_state.trace_url)
    for a in st.session_state.get("actions", []):
        with st.container(border=True):
            amt = a.get("amount_usd")
            head = f"**{a.get('action', '')}**"
            if isinstance(amt, int | float) and amt:
                head += f", {usd(float(amt))}"
            if a.get("kind"):
                head += f"  `{a['kind']}`"
            if a.get("risk"):
                head += f"  `{a['risk']} risk`"
            st.markdown(head)
            st.markdown(f"{a.get('rationale', '')}\n\nRisk if ignored: {a.get('risk_if_ignored', '')}")
            c = a.get("critic")
            if c:
                lines = [f"**Review:** {c.get('note') or c.get('verdict', '')}"]
                lines += [str(i) for i in c.get("issues", [])]
                lines.append(str(c.get("backtest_note", "")))
                (st.success if c.get("verdict") == "pass" else st.warning)("  \n".join(lines))
            status = a.get("status", "proposed")
            if a.get("needs_approval", True) is False and status == "proposed":
                st.caption("Low risk, for information. No approval needed.")
            c1, c2, _ = st.columns([1, 1, 6])
            for col, verdict in ((c1, "approved"), (c2, "rejected")):
                if col.button(verdict.title(), key=f"{verdict}-{a['id']}", disabled=status != "proposed"):
                    assert agent is not None  # actions only exist after an agent run
                    a["status"] = verdict
                    # verdict + (mock) execution, traced on this run and logged in `decisions`
                    for w in agent.apply_verdict(
                        a, verdict, st.session_state.run_id, "demo-user", st.session_state.get("trace_url", "")
                    ):
                        st.warning(w)
                    st.rerun()
            if status != "proposed":
                st.caption(status.title() + (f". {a['effect']}" if a.get("effect") else ""))

    st.subheader("Decisions")
    if LIVE:
        try:
            st.dataframe(
                db.recent_decisions(),
                width="stretch",
                hide_index=True,
                column_config={"trace_url": st.column_config.LinkColumn("trace", display_text="open")},
            )
        except Exception as e:  # noqa: BLE001
            st.caption(f"Audit log unavailable: {e}")

with tab_bt:
    st.caption(
        f"Quarters the model never saw, forecast {horizon} ahead from each cut and scored against "
        f"last year's same quarter. Lower MASE is better."
    )
    if st.button("Run backtest"):
        st.session_state.bt_key = sel
    if st.session_state.get("bt_key") == sel:
        try:
            r = run_backtest(state, drug, horizon, LIVE)
            m = r["mean"]
            c1, c2, c3 = st.columns(3)
            c1.metric("MASE Timestral", f"{m['Timestral']:.2f}", border=True, height="stretch")
            c2.metric(
                "MASE seasonal naive",
                f"{m['Seasonal naive']:.2f}",
                delta=f"{m['Timestral'] - m['Seasonal naive']:+.2f}",
                delta_color="inverse",
                border=True,
                height="stretch",
            )
            c3.metric("80% coverage", f"{m['coverage_80']:.0%}", border=True, height="stretch")
            if r.get("trace_url"):
                st.link_button("Trace", r["trace_url"])
            lw = r["last_window"]
            ctx = y.loc[: lw.index[0]].iloc[-12:]
            f2 = go.Figure()
            band(f2, lw.index, lw["q10"], lw["q90"], "80% range", 0.15)
            f2.add_scatter(
                x=ctx.index,
                y=ctx.values,
                name="Seen",
                mode="lines",
                line=dict(color=INK, width=2),
                hovertemplate="%{y:,.0f} Rx",
            )
            f2.add_scatter(
                x=lw.index,
                y=lw["q50"],
                name="Forecast",
                mode="lines",
                line=dict(color=ACCENT, width=2.5, dash="dot"),
                hovertemplate="%{y:,.0f} Rx",
            )
            f2.add_scatter(
                x=lw.index,
                y=lw["actual"],
                name="Actual",
                mode="markers",
                hovertemplate="%{y:,.0f} Rx",
                marker=dict(size=11, color=CORAL, line=dict(color="white", width=2)),
            )
            f2.add_vline(x=ctx.index[-1], line=dict(color=MUTED, width=1, dash="dot"))
            f2.update_layout(
                height=340,
                title=dict(text="Last held-out window", font=dict(size=15)),
                yaxis_title="Prescriptions per quarter",
                xaxis=dict(dtick="M6", tickformat="Q%q %Y"),
            )
            st.plotly_chart(f2, width="stretch")
            pw_ = r["per_window"].copy()
            pw_.index = [quarter_label(t) for t in pw_.index]
            st.dataframe(pw_.round(2), width="stretch")
        except Exception as e:  # noqa: BLE001
            st.error(f"Backtest failed: {e}")


@st.cache_data(ttl=60, show_spinner="Reading Langfuse")
def lf_summary(days: int) -> dict:
    return obs.summary(days)


with tab_obs:
    days = st.radio("Window", [1, 7, 30], index=1, horizontal=True, format_func=lambda d: f"{d} days")
    lfs = lf_summary(days)
    if not lfs:
        st.info("Langfuse is unreachable.")
    else:
        st.caption("Every agent run is a Langfuse trace with scores. Live from the Langfuse metrics API.")
        cpa = lfs["cost_per_approved"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Agent runs", lfs["runs"], border=True)
        c2.metric("Cost per run", f"${lfs['cost_per_run']:.3f}", border=True)
        c3.metric("Cost per approved decision", f"${cpa:.3f}" if cpa is not None else "n/a", border=True)
        c4.metric("Latency p50 / p95", f"{lfs['p50_s']:.0f} s / {lfs['p95_s']:.0f} s", border=True)
        st.caption(
            f"Timestral runs self-hosted, so forecasts cost no API money. "
            f"Total Mistral spend: ${lfs['cost_total']:.2f}. Fallback runs: {lfs['fallbacks']}."
        )
        labels = {
            "human_verdict": "Approved by a human",
            "critic_agreement": "Critic agrees with the human",
            "cites_range": "Rationale cites q50 and q90",
            "amounts_match": "Amounts match the forecast",
            "critic_pass_rate": "Critic pass rate",
            "backtest_coverage_80": "Backtest 80% coverage",
            "backtest_mase": "Backtest MASE (lower is better)",
        }
        rows = [{"score": lbl, "mean": v[0], "n": v[1]} for k, lbl in labels.items() if (v := lfs["scores"].get(k))]
        if rows:
            st.dataframe(
                pd.DataFrame(rows),
                width="stretch",
                hide_index=True,
                column_config={"mean": st.column_config.NumberColumn(format="%.2f")},
            )
