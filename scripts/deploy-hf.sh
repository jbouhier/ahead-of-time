#!/usr/bin/env bash
# Push the app to a Hugging Face Docker Space (free CPU: 2 vCPU / 16 GB).
#   One-time: `uv tool install huggingface_hub` then `hf auth login` (write token).
#   Usage:    scripts/deploy-hf.sh <hf-user>/<space-name>
# Secrets are NOT uploaded: set them in the Space → Settings → Variables and secrets:
#   MISTRAL_API_KEY, MISTRAL_AGENT_MODEL, CLICKHOUSE_HOST/PORT/USER/PASSWORD/DATABASE/SECURE,
#   LANGFUSE_PUBLIC_KEY/SECRET_KEY/BASE_URL, APP_PASSWORD (gate the public URL!)
set -euo pipefail
SPACE="${1:?usage: $0 <hf-user>/<space-name>}"
cd "$(dirname "$0")/.."
STAGE="$(mktemp -d)"; trap 'rm -rf "$STAGE"' EXIT
cp -R Dockerfile .dockerignore pyproject.toml uv.lock .python-version src .streamlit "$STAGE"/
cp deploy/hf-space/README.md "$STAGE"/README.md
find "$STAGE" -name __pycache__ -prune -exec rm -rf {} +
hf repo create "$SPACE" --repo-type space --space-sdk docker --private --exist-ok
hf upload "$SPACE" "$STAGE" . --repo-type space --commit-message "deploy $(git rev-parse --short HEAD)"
echo "→ https://huggingface.co/spaces/$SPACE  (set secrets, then it builds ~5 min)"
