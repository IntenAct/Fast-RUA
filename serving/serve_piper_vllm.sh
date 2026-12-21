#!/usr/bin/env bash
# piper local 4B defaults. The standard launcher owns vLLM and the tool-call parser.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd -P)
if [[ $# -gt 0 && $1 != -* ]]; then
  MODEL_PATH=$1
  shift
fi
export MODEL_PATH="${MODEL_PATH:?Pass the checkpoint directory as the first argument or MODEL_PATH}"
export PYTHON_BIN="${PYTHON_BIN:-$root/.venv-serving/bin/python}"
export SERVED_NAME="${MODEL:-${SERVED_NAME:-fast-rua-4b-sft}}"
export HOST=127.0.0.1 PORT="${VLLM_PORT:-18080}"
export CUDA_VISIBLE_DEVICES="${VLLM_GPUS:-0}" VLLM_USE_FLASHINFER_SAMPLER=0
export SPEC_METHOD="${SPEC_METHOD:-none}" ENABLE_THINKING=false
export TEMPERATURE="${TEMPERATURE:-0.35}" TOP_P="${TOP_P:-0.9}"
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}" MAX_NUM_SEQS="${MAX_NUM_SEQS:-1}"
export MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-1024}" MAX_IMAGES="${MAX_IMAGES:-20}"
export MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-8192}" GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.85}"
if [[ ${PIPER_ENFORCE_EAGER:-${piper_enforce_eager:-1}} == 1 ]]; then set -- --enforce-eager "$@"; fi
exec bash "$root/serving/serve_vllm.sh" "$@"
