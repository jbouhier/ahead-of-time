set dotenv-load := false  # the app reads .env itself

# list recipes
default:
    @just --list

# install deps and create .env if missing
setup:
    uv sync
    test -f .env || cp .env.example .env

# smoke test: every line should say OK
smoke:
    uv run ahead-of-time

# run the demo app
app:
    uv run streamlit run src/ahead_of_time/app.py

# lint + format + type check
check:
    uv run ruff check --fix
    uv run ruff format
    uv run ty check

# optional: local copy of the Medicaid files (~4 GB), offline work only
data:
    scripts/fetch-medicaid.sh

# ClickHouse pulls the Medicaid files by URL, then builds rx:<state>:<drug> series
ingest:
    uv run python -m ahead_of_time.ingest

# start local ClickHouse fallback
db-up:
    docker compose up -d

# stop local ClickHouse
db-down:
    docker compose down

# public URL to the local app (needs cloudflared)
share:
    cloudflared tunnel --url http://localhost:8501

# deploy to a Hugging Face Space, e.g. just deploy me/pharmacast
deploy space:
    scripts/deploy-hf.sh {{space}}

# refresh vendor docs for coding agents
docs:
    scripts/fetch-docs.sh

# Langfuse: push prompts, score configs and the eval dataset (idempotent)
lf-setup:
    uv run python scripts/langfuse_setup.py

# forecast + backtest every series into ClickHouse (state-wide budgets), about 4 min
forecast-all:
    uv run python scripts/forecast_all.py

# score past runs against actuals; replay a past decision with: just realized --replay TX "LANTUS SOL"
[positional-arguments]
realized *args:
    uv run python -m ahead_of_time.realized "$@"

# offline agent eval over the Langfuse dataset, e.g. just eval --limit 3
eval *args:
    uv run python scripts/eval_agent.py {{args}}
