#!/usr/bin/env bash
# MOCK, PERCEPTION_ONLY and ALLOW_MOTION select mutually exclusive modes.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd -P)
HARNESS=$ROOT/harness
PYTHON=${piper_python:-${piper_venv:-$ROOT/.venv-piper}/bin/python}
export OPENBLAS_NUM_THREADS=${piper_blas_threads:-1}
# Exclude the workstation's ROS 3.10 packages from the Python 3.12 controller.
command=(env PYTHONPATH="$HARNESS/src" "$PYTHON" -u -m rua_harness.real.piper)
if [[ -n ${ROBOT_CONFIG:-} ]]; then command+=(--robot-config "$ROBOT_CONFIG"); fi
case "${MOCK:-0}:${ALLOW_MOTION:-0}:${PERCEPTION_ONLY:-0}" in
  0:0:0) exec "${command[@]}" --check "$@" ;;
  1:0:0) command+=(--mock) ;;
  0:1:0) command+=(--allow-motion) ;;
  0:0:1)
    command+=(--perception-only)
    : "${SCRIPT:?Set SCRIPT for read-only perception}"
    ;;
  *)
    echo "Choose only one of MOCK=1, PERCEPTION_ONLY=1 or ALLOW_MOTION=1." >&2; exit 2
    ;;
esac
: "${TASK:?Set TASK for a piper episode}"
# shellcheck source=_common.sh
source "$ROOT/examples/eval/_common.sh"
load_harness_env
OUT_DIR=${OUT_DIR:-$ROOT/runs/eval_piper_real}
log_dir=${SERVER_LOG_DIR:-$OUT_DIR/server_logs}
PYTHON_BIN=${PYTHON_BIN:-$ROOT/.venv-serving/bin/python}
command+=(--task "$TASK" --results "$OUT_DIR" --step-limit "${STEP_LIMIT:-1000}")
if [[ -n ${SETTINGS_CONFIG:-} ]]; then command+=(--config "$SETTINGS_CONFIG"); fi
if [[ -n ${SCRIPT:-} ]]; then command+=(--script "$SCRIPT"); fi

wait_piper_service() {
  local url=$1 pid=$2 log=$3
  for ((i = 0; i < 300; i++)); do
    if ! kill -0 "$pid" 2> /dev/null; then
      tail -n 30 "$log" >&2; return 1
    fi
    if _http_ready "$url"; then return 0; fi
    sleep 2
  done
  echo "Timed out waiting for $url. See $log." >&2
  return 1
}
cleanup_piper_services() {
  _eval_cleanup
  for pid in "${_EVAL_SERVER_PIDS[@]}"; do wait "$pid" 2> /dev/null || true; done
}
trap cleanup_piper_services EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

_needs_sam3=0
if [[ ${NO_SAM3:-0} != 1 && -z ${SAM3_URL:-} && -n ${SAM3_CHECKPOINT_PATH:-} ]]; then
  _needs_sam3=1
fi
_needs_vllm=0
if [[ -n ${MODEL_PATH:-} && -z ${SCRIPT:-} ]]; then
  _needs_vllm=1
fi
if ((_needs_sam3 || _needs_vllm)); then
  VLLM_GPUS=${VLLM_GPUS:-0}
  _resolve_eval_gpus
fi

if [[ ${NO_SAM3:-0} == 1 ]]; then
  command+=(--no-sam3)
elif [[ -n ${SAM3_URL:-} ]]; then
  command+=(--sam3-url "$SAM3_URL")
elif [[ -n ${SAM3_CHECKPOINT_PATH:-} ]]; then
  SAM3_PORT=${SAM3_PORT:-18300}
  SAM3_URL=http://127.0.0.1:$SAM3_PORT
  if ! _http_ready "$SAM3_URL/health"; then
    mkdir -p "$log_dir"
    CUDA_VISIBLE_DEVICES=${SAM3_GPU:-0} "${SAM3_PYTHON:-$PYTHON_BIN}" "$HARNESS/services/sam3_server.py" \
      --port "$SAM3_PORT" --checkpoint "$SAM3_CHECKPOINT_PATH" > "$log_dir/sam3.log" 2>&1 &
    _EVAL_SERVER_PIDS+=("$!")
    wait_piper_service "$SAM3_URL/health" "$!" "$log_dir/sam3.log"
  fi
  command+=(--sam3-url "$SAM3_URL")
fi

if ((_needs_vllm)); then
  mkdir -p "$log_dir"
  VLLM_PORT=${VLLM_PORT:-18080}
  GW_PORT=${GW_PORT:-48710}
  MODEL=${MODEL:-${SERVED_NAME:-fast-rua-4b-sft}}
  TEMPERATURE=${TEMPERATURE:-0.35}
  TOP_P=${TOP_P:-0.9}
  API_BASE="http://127.0.0.1:$GW_PORT/v1"
  if _http_ready "$API_BASE" || _http_ready "http://127.0.0.1:$VLLM_PORT/v1/models"; then
    echo "Local port already in use. Set GW_PORT and VLLM_PORT, or omit MODEL_PATH to reuse a service." >&2
    exit 2
  fi
  echo "Starting local vLLM. See $log_dir/vllm.log"
  export MODEL VLLM_PORT GW_PORT PYTHON_BIN VLLM_GPUS GPU_MEM_UTIL TEMPERATURE TOP_P
  bash "$ROOT/serving/serve_piper_vllm.sh" "$MODEL_PATH" > "$log_dir/vllm.log" 2>&1 &
  _EVAL_SERVER_PIDS+=("$!")
  wait_piper_service "http://127.0.0.1:$VLLM_PORT/v1/models" "$!" "$log_dir/vllm.log"
  SERVER_LOG_DIR="$log_dir" bash "$ROOT/serving/serve_piper_gateway.sh" > "$log_dir/gateway.log" 2>&1 &
  _EVAL_SERVER_PIDS+=("$!")
  wait_piper_service "$API_BASE" "$!" "$log_dir/gateway.log"
fi
if [[ -n ${API_BASE:-} ]]; then command+=(--api-base "$API_BASE"); fi
if [[ -n ${MODEL:-} ]]; then command+=(--model "$MODEL"); fi
if ((${#_EVAL_SERVER_PIDS[@]} == 0)); then
  exec "${command[@]}" "$@"
fi

# When this shell owns services, forward a signal addressed only to the launcher
# and let the operator-stop handler finish before tearing the services down.
stop_piper_episode() {
  trap '' INT TERM
  kill -"$1" "$episode_pid" 2> /dev/null || true
  wait "$episode_pid" || true
  exit "$2"
}
"${command[@]}" "$@" <&0 &
episode_pid=$!
trap 'stop_piper_episode INT 130' INT
trap 'stop_piper_episode TERM 143' TERM
wait "$episode_pid"
