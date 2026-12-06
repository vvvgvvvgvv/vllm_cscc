#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
# shellcheck source=cscc_env.sh
source "${ROOT_DIR}/scripts/cscc_env.sh"

MODEL_PATH=${MODEL_PATH:-"$(dirname -- "${ROOT_DIR}")/Qwen3.5-27B"}
SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-Qwen3.5-27B}
PORT=${PORT:-8001}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-128}
MAX_NUM_BATCHED_TOKENS=${MAX_NUM_BATCHED_TOKENS:-4096}
GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.95}
VLLM_BIN=${VLLM_BIN:-vllm}

if [[ ! -d "${MODEL_PATH}" ]]; then
  echo "Model directory does not exist: ${MODEL_PATH}" >&2
  exit 2
fi
if ! command -v "${VLLM_BIN}" >/dev/null 2>&1; then
  echo "vLLM executable not found: ${VLLM_BIN}" >&2
  exit 3
fi

if [[ "${CSCC_PRINT_ENV:-1}" == "1" ]]; then
  env | sort | grep -E '^(VLLM_CSCC_|VLLM_CACHE_ROOT|TRITON_CACHE_DIR)'
fi

exec "${VLLM_BIN}" serve "${MODEL_PATH}" \
  --served-model-name "${SERVED_MODEL_NAME}" \
  --port "${PORT}" \
  --trust-remote-code \
  --dtype bfloat16 \
  --tensor-parallel-size 1 \
  --max-num-seqs "${MAX_NUM_SEQS}" \
  --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
  --default-chat-template-kwargs '{"enable_thinking": false}' \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  "$@"
