#!/usr/bin/env bash
# Run the harness once per model and save a JSON for each, then summarize.
#
#   export OPENROUTER_API_KEY=sk-or-...
#   ./compare-models.sh qwen/qwen3-8b meta-llama/llama-3.3-70b-instruct
#
# Env overrides:  N=100 C=4 MAXTOK=200 ./compare-models.sh <models...>
#
# Find valid model slugs with:
#   curl -s https://openrouter.ai/api/v1/models | jq -r '.data[].id' | sort

set -euo pipefail

: "${OPENROUTER_API_KEY:?set OPENROUTER_API_KEY first}"
[ $# -ge 1 ] || { echo "usage: $0 <model-slug> [model-slug ...]"; exit 1; }

BASE_URL="${BASE_URL:-https://openrouter.ai/api/v1}"
N="${N:-40}"
C="${C:-4}"
MAXTOK="${MAXTOK:-200}"

for model in "$@"; do
  label="or-$(echo "$model" | tr '/:' '--')"
  echo ""
  echo "### $model  (n=$N, c=$C, max_tokens=$MAXTOK)"
  node bench.mjs \
    --base-url "$BASE_URL" \
    --api-key "$OPENROUTER_API_KEY" \
    --model "$model" \
    -n "$N" -c "$C" \
    --max-tokens "$MAXTOK" \
    --label "$label"
done

echo ""
echo "### comparison"
node summarize.mjs or-
