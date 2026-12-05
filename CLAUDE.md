# Pharmacast — hackathon project

Mistral × ClickHouse hackathon, Paris, Sat 5 Dec 2026. Hacking 10:30 → demos 17:30.
Theme: **forecast, then prescribe**.
Topic: Medicaid drug budgets (see `docs/DEMO.md` → Topic & pitch). Data: `docs/INGEST.md` → Medicaid. Optimise for a working, demoable end-to-end loop over polish.

## Hard rules — every change must keep these true
1. Stack: **Timestral** (forecast), **Mistral Large 4** (agent), **ClickHouse** (data), **Langfuse** (tracing).
2. Timestral forecasts; the agent decides.
3. Every agent run is traced in Langfuse (`@observe`; call `get_client().flush()` in short-lived processes).
4. One backtest on data the model never saw (`backtest.py`: holdout, MASE vs seasonal naive, 80% coverage).
5. Nothing touches the real world without a human approving it (actions are *proposed*; `decisions` table logs verdicts).

## Stack facts (verified 2026-12-04 — do not guess APIs, check docs/vendor/)
- **Timestral is self-hosted only** (no Mistral API endpoint). `from timestral import TimestralForecaster`;
  `.from_pretrained("mistralai/Timestral-209M")`; `.forecast(ctx (B,V,T), prediction_length=H, past_covariates=, known_covariates=)`
  → `.quantiles (B,V,H,21)`, `.median`, `.quantile(q)`. CPU fine. See `docs/vendor/timestral-README.md`.
- **Mistral SDK v3**: `from mistralai.client import Mistral` (NOT `from mistralai import Mistral`).
  Large 4 model id: `mistral-large-4-0` (alias `mistral-large-latest`); supports `reasoning_effort` low/medium/high.
- **Langfuse SDK v5**: `from langfuse import observe, get_client, propagate_attributes`. See `docs/vendor/langfuse-mistral.md`.
- **ClickHouse**: Cloud service *Hackathon* (id 08d4c165-d197-47ca-b50e-074cf2c9ac08, AWS eu-central-1) via `.env`;
  app uses `clickhouse-connect` over HTTPS — **port 443** (venue wifi blocks 8443). Admin/ingest via `clickhousectl` (run from repo root) — see `docs/INGEST.md`.
  Local fallback: `docker compose up -d` (then point `.env` back at localhost:8123).
  A ClickHouse MCP server is configured in `.mcp.json` — use it to inspect data/schemas directly.
- Python 3.15 + uv. Run things with `uv run ...`.

## Layout
- `src/ahead_of_time/config.py` env settings · `db.py` ClickHouse client + schema (`series`, `forecasts`, `decisions`)
- `observability.py` Langfuse prompts, typed scores, human verdict · `scripts/langfuse_setup.py` (`just lf-setup`), `scripts/eval_agent.py` (`just eval`), see `docs/OBSERVABILITY.md`
- `forecast.py` Timestral wrapper → DataFrame q10/q50/q90 · `backtest.py` · `agent.py` Large 4 proposals (JSON)
- `ingest.py` Medicaid → `sdud`, `nadac`, `rx:` series · `smoke.py` service checks (`uv run ahead-of-time`) · `app.py` Streamlit demo (`uv run streamlit run src/ahead_of_time/app.py`)

## Docs for agents
`docs/vendor/` holds llms.txt dumps (Mistral, ClickHouse, Langfuse) and the Timestral README.
Grep them before writing API calls. Refresh with `scripts/fetch-docs.sh`.

## Working style
- Commands live in the `justfile` (`just` lists them).
- Small, runnable increments; re-run `just smoke` after touching integrations.
- After each change run `just check` (Ruff lint + format, ty).
  Ruff must pass; ty errors on pandas typing can be left as warnings if fixing them costs time.
- Never hardcode keys; everything via `.env`.
- Feature freeze 16:30 — after that only demo fixes.
