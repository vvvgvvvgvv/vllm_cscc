#!/usr/bin/env bash

CSCC_ROOT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export CSCC_ROOT_DIR

# Final service switches. Every VLLM_CSCC_* variable is documented in
# docs/cscc_environment_variables.md.
export VLLM_CSCC_FUSE_QWEN35_GDN_INPUT_PROJ=1
export VLLM_CSCC_GDN_WARMUP_ONCE=1
export VLLM_CSCC_GDN_WARMUP_FAST_INIT=1
export VLLM_CSCC_GDN_PREFILL_FAST_PATH=1
export VLLM_CSCC_GDN_EMPTY_CORE_OUT=1
export VLLM_CSCC_GDN_SKIP_FULL_SLICES=1
export VLLM_CSCC_GDN_INITIAL_STATE_FASTPATH=1
export VLLM_CSCC_GDN_STATE_DTYPE_FASTPATH=1
export VLLM_CSCC_GDN_STRIDED_FLAT_GATING=1
export VLLM_CSCC_GFX936_A3_GQA6_PREFILL=1
export VLLM_CSCC_GFX936_A3_PARTIAL_PREFILL=1
export VLLM_CSCC_GFX936_AITER_GQA6_PREFILL=1
export VLLM_CSCC_GFX936_ADAPTIVE_DECODE_SEGMENTS=1
export VLLM_CSCC_GFX936_DECODE_SCALAR_BLOCK_TABLE=0

# Broad AITER routing is deliberately disabled. Only the strictly gated GQA6
# fallback above may use AITER.
unset VLLM_ROCM_USE_AITER
unset VLLM_ROCM_USE_AITER_UNIFIED_ATTENTION

CSCC_RUNTIME_CACHE_ROOT=${CSCC_RUNTIME_CACHE_ROOT:-/tmp/vllm_cscc_cache}
mkdir -p "${CSCC_RUNTIME_CACHE_ROOT}/triton" "${CSCC_RUNTIME_CACHE_ROOT}/compile"
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-"${CSCC_RUNTIME_CACHE_ROOT}/triton"}
export VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-"${CSCC_RUNTIME_CACHE_ROOT}/compile"}

default_tunable_pattern="${CSCC_ROOT_DIR}/artifacts/qwen35_gemm_smoke_%d.csv"
export VLLM_CSCC_GFX936_TUNABLEOP_FILE=${VLLM_CSCC_GFX936_TUNABLEOP_FILE:-${default_tunable_pattern}}
tunable_device_zero=${VLLM_CSCC_GFX936_TUNABLEOP_FILE//%d/0}
if [[ -s "${tunable_device_zero}" ]]; then
  export VLLM_CSCC_GFX936_TUNABLEOP_CACHE=1
else
  export VLLM_CSCC_GFX936_TUNABLEOP_CACHE=0
  echo "WARNING: TunableOp cache missing: ${tunable_device_zero}" >&2
fi

# The loader sets these internal PyTorch variables only when the validated
# target-generated table exists. Clear inherited values first.
unset PYTORCH_TUNABLEOP_ENABLED
unset PYTORCH_TUNABLEOP_TUNING
unset PYTORCH_TUNABLEOP_RECORD_UNTUNED
unset PYTORCH_TUNABLEOP_FILENAME
