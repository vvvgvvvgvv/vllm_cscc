# CSCC Runtime Environment Variables

This document lists every `VLLM_CSCC_*` variable present in the submitted
runtime source. Values are read when Python modules are imported, so changing
them requires a service restart.

## Final configuration

On the official `/opt/hyhal` target, `vllm/env_override.py` applies the final
validated values before importing PyTorch or any model/attention module. This
also covers evaluator-controlled startup that invokes `vllm serve` directly.
`scripts/cscc_env.sh` applies the same values for manual and reproducible runs.
An explicitly supplied value still overrides the target default.

| Variable | Default in source | Final value | Purpose and configuration reason |
|---|---:|---:|---|
| `VLLM_CSCC_FUSE_QWEN35_GDN_INPUT_PROJ` | `1` | `1` | Uses one packed QKVZBA projection for Qwen3.5 GDN input instead of separate QKVZ and BA projections. This reduces launch and memory traffic while preserving checkpoint loading through stacked parameter mapping. |
| `VLLM_CSCC_GDN_WARMUP_ONCE` | `1` | `1` | Deduplicates GDN prefill warmup by a shape/device key so identical layers do not repeat compilation-oriented warmup. |
| `VLLM_CSCC_GDN_WARMUP_FAST_INIT` | `1` | `1` | Uses lightweight initialization for GDN warmup tensors; warmup results never enter model output. |
| `VLLM_CSCC_GDN_PREFILL_FAST_PATH` | `1` | `1` | Selects the pure non-speculative prefill path when metadata proves no decode/speculative tokens are mixed into the batch. It avoids generic indexing and merge work. |
| `VLLM_CSCC_GDN_EMPTY_CORE_OUT` | `1` | `1` | Allocates the GDN core output with `empty` because the selected core path overwrites all live output positions. Padding is explicitly zeroed where required. |
| `VLLM_CSCC_GDN_SKIP_FULL_SLICES` | `1` | `1` | Avoids creating redundant full-range tensor slices when `num_actual_tokens` already covers the complete buffer. |
| `VLLM_CSCC_GDN_INITIAL_STATE_FASTPATH` | `0` | `1` | Uses CPU-side metadata for all-true/all-false initial-state cases, avoiding a GPU synchronization and unnecessary mask multiply. Mixed-state batches retain the original implementation. |
| `VLLM_CSCC_GDN_STATE_DTYPE_FASTPATH` | `0` | `1` | Skips a no-op recurrent-state dtype conversion when producer and cache dtypes already match. The original conversion remains for differing dtypes. |
| `VLLM_CSCC_GDN_STRIDED_FLAT_GATING` | `0` | `1` | For the exact 4096-token, 48-head fused-projection view, keeps strided A/B slices and launches the stride-aware two-dimensional gating kernel. Other shapes are made contiguous inside the opaque GDN custom-op boundary. |
| `VLLM_CSCC_GFX936_A3_GQA6_PREFILL` | `0` | `1` | Enables the A3 paged-prefill kernel for the exact gfx936 BF16 Qwen3.5 GQA6 long-prefill layout. It is guarded by model shape, cache layout, token range, and attention features. |
| `VLLM_CSCC_GFX936_A3_PARTIAL_PREFILL` | `0` | `1` | Extends the same validated A3 implementation to pure prefill batches with 1024-4096 total query tokens and at most eight sequences. Mixed decode batches are excluded. |
| `VLLM_CSCC_GFX936_AITER_GQA6_PREFILL` | `0` | `1` | Arms a strict AITER unified-attention fallback for the same gfx936 BF16 GQA6 family. A3 has precedence; all unsupported layouts keep vLLM Triton attention. Broad AITER routing remains disabled. |
| `VLLM_CSCC_GFX936_ADAPTIVE_DECODE_SEGMENTS` | `0` | `1` | Uses 16 split-softmax segments below 12288 KV tokens and 32 segments at or above that threshold for the exact block784/head256/GQA6 decode layout. |
| `VLLM_CSCC_GFX936_DECODE_SCALAR_BLOCK_TABLE` | `0` | `0` | Optional scalar block-table load experiment. It is intentionally disabled in the final service because the single-request 8K replay showed a small regression and the largest synthetic allocation hit a ROCm VM fault. The vector path is the final path. |
| `VLLM_CSCC_GFX936_TUNABLEOP_CACHE` | `0` | `1` when CSV exists | Requests loading of the target-generated PyTorch TunableOp table. The target bootstrap enables the loader only under `/opt/hyhal`; a missing or invalid table fails closed to native selection. |
| `VLLM_CSCC_GFX936_TUNABLEOP_FILE` | empty | auto-discovered packaged table, or absolute override | The loader first uses the CSV packaged beside `vllm/env_override.py`, then the repository `artifacts/qwen35_gemm_smoke_%d.csv`. `%d` is replaced by the device index. An explicit override must be absolute and valid. |

## Exact attention gates

The A3/AITER path is armed only when all relevant checks pass:

- ROCm `gfx936`;
- BF16 query, KV cache, and output;
- 24 query heads, 4 KV heads, head size 256;
- Qwen3.5 cache block 784 with unit innermost strides;
- decoder causal attention without sliding window, ALiBi, sinks, softcap, or
  output quantization;
- pure prefill metadata, total query tokens in the validated range, and at
  most eight sequences;
- randomized non-contiguous block-table replay passing numerical comparison.

Any mismatch uses the original vLLM path. No scheduler decision is changed.

## Supporting runtime variables

These variables are not custom optimization switches, but the run script sets
or clears them for reproducibility.

| Variable | Configuration | Reason |
|---|---|---|
| `VLLM_ROCM_USE_AITER` | unset | Prevents broad AITER dispatch outside the strict GQA6 fallback. |
| `VLLM_ROCM_USE_AITER_UNIFIED_ATTENTION` | unset | Prevents the global unified-attention override. |
| `TRITON_CACHE_DIR` | `${CSCC_RUNTIME_CACHE_ROOT}/triton` | Writable Triton compilation cache; not included in submission. |
| `VLLM_CACHE_ROOT` | `${CSCC_RUNTIME_CACHE_ROOT}/compile` | Writable vLLM/Torch compile cache; not included in submission. |
| `MODEL_PATH` | sibling `Qwen3.5-27B` by default | Absolute or relative checkpoint directory supplied by evaluator. |
| `PORT` | `8001` | OpenAI-compatible API port. |
| `MAX_NUM_SEQS` | `128` | Matches the measured service configuration. |
| `MAX_NUM_BATCHED_TOKENS` | `4096` | Matches chunked-prefill and benchmark configuration. |
| `GPU_MEMORY_UTILIZATION` | `0.95` | Reserves target memory for model, states, graphs, and KV cache. |

## PyTorch variables set internally

When both TunableOp custom variables validate successfully,
`vllm/env_override.py` sets these values before importing PyTorch:

```text
PYTORCH_TUNABLEOP_ENABLED=1
PYTORCH_TUNABLEOP_TUNING=0
PYTORCH_TUNABLEOP_RECORD_UNTUNED=0
PYTORCH_TUNABLEOP_FILENAME=<absolute per-device pattern>
```

Online tuning and untuned-shape recording are disabled. Shapes absent from the
five-row table retain PyTorch's native algorithm selection.

## Rollback

All custom switches are import-time switches. To return to the source default,
set the desired switch to `0` and restart. A complete rollback is:

```bash
export VLLM_CSCC_GDN_STRIDED_FLAT_GATING=0
export VLLM_CSCC_GFX936_A3_GQA6_PREFILL=0
export VLLM_CSCC_GFX936_A3_PARTIAL_PREFILL=0
export VLLM_CSCC_GFX936_AITER_GQA6_PREFILL=0
export VLLM_CSCC_GFX936_ADAPTIVE_DECODE_SEGMENTS=0
export VLLM_CSCC_GFX936_TUNABLEOP_CACHE=0
unset VLLM_CSCC_GFX936_TUNABLEOP_FILE
```

The baseline implementation remains in source behind every gate.
