#!/usr/bin/env bash
# Use the same model name and ports as serve_piper_vllm.sh.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd -P)
logs=${SERVER_LOG_DIR:-${OUT_DIR:-$root/runs/eval_piper_real}/server_logs}
exec "${PYTHON_BIN:-$root/.venv-serving/bin/python}" -u "$root/serving/local_gateway.py" \
  --host 127.0.0.1 --port "${GW_PORT:-48710}" --model "${MODEL:-${SERVED_NAME:-fast-rua-4b-sft}}" \
  --upstream "${UPSTREAM:-http://127.0.0.1:${VLLM_PORT:-18080}/v1/chat/completions}" \
  --cancel-on-disconnect --timeout "${GATEWAY_TIMEOUT:-600}" \
  --temperature "${TEMPERATURE:-0.35}" --top-p "${TOP_P:-0.9}" --records-dir "$logs/requests" "$@"
