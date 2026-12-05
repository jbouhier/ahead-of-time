#!/usr/bin/env bash
# Refresh vendor docs for coding agents (Timestral/Large 4 may postdate model training).
set -euo pipefail
cd "$(dirname "$0")/../docs/vendor"
get() { curl -fsSL -A "Mozilla/5.0" -o "$1" "$2" && echo "ok  $1"; }
get mistral-llms.txt       https://docs.mistral.ai/llms.txt
get mistral-llms-full.txt  https://docs.mistral.ai/llms-full.txt
get clickhouse-llms.txt    https://clickhouse.com/docs/llms.txt
get langfuse-llms.txt      https://langfuse.com/llms.txt
get langfuse-mistral.md    https://langfuse.com/integrations/model-providers/mistral-sdk.md
get timestral-README.md    https://raw.githubusercontent.com/mistralai/timestral/main/README.md
