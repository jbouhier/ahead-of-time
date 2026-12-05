# Setup

Tools: Python 3.15, [uv](https://docs.astral.sh/uv/), [just](https://just.systems) (`brew install just`). Then `just setup`.

## Accounts & keys

| Service | Where | What goes in `.env` |
|---|---|---|
| Mistral | https://console.mistral.ai | `MISTRAL_API_KEY` (Large 4 = `mistral-large-4-0`; hackathon credits at kickoff) |
| ClickHouse Cloud | https://clickhouse.cloud | `CLICKHOUSE_HOST/PORT=443/USER/PASSWORD/SECURE=true`, plus `CLICKHOUSE_CLOUD_API_KEY/SECRET` for `clickhousectl` |
| Langfuse | https://cloud.langfuse.com | `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_BASE_URL` |
| Hugging Face | — | nothing: Timestral weights are public |

Optional: `APP_PASSWORD` gates the app when shared publicly.

## Timestral

Self-hosted, no API. Runs on CPU via the `timestral` package. First run downloads the weights
(209M ≈ 837 MB) to the Hugging Face cache. Smaller models: set `TIMESTRAL_MODEL` to
`mistralai/Timestral-28M` or `-5M`.

## Local ClickHouse (fallback)

```bash
docker compose up -d
```
Then point `.env` at `localhost:8123`, user `default`, password `hackathon`, `CLICKHOUSE_SECURE=false`.

## Tools for coding agents

- `.mcp.json`: ClickHouse MCP server (`uvx --env-file .env mcp-clickhouse`). Restart Claude Code to load it.
- `clickhousectl`: `uv tool install clickhousectl`; run from the repo root so it reads `.env`.
- `docs/vendor/`: Mistral / ClickHouse / Langfuse docs + Timestral README. Refresh: `scripts/fetch-docs.sh`.

## Smoke checklist (before 12:00 on the day)

`just smoke` should print OK for:

- [ ] mistral
- [ ] timestral
- [ ] clickhouse (also creates the schema)
- [ ] langfuse (then check a trace appears in the dashboard)
