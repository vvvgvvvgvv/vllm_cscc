# gfx936 GQA6 Prefill Dispatch

## Dispatch hierarchy

The final service uses a strict prefill hierarchy for Qwen3.5-27B:

1. A3 paged-prefill variant for validated pure-prefill batches;
2. target-installed AITER unified attention as a fallback;
3. original vLLM Triton attention for every unsupported layout.

A3 covers 1024-4096 total query tokens and at most eight sequences. The long
flag separately records the 4096-query, KV-at-least-8192 case. A3 always has
precedence when both A3 and AITER are armed.

## Shared gate

- ROCm gfx936;
- BF16 query, KV cache, and output;
- 24 query heads, 4 KV heads, head size 256;
- block784 service KV layout and unit innermost strides;
- decoder causal attention without sliding window, ALiBi, sink, softcap, or
  output quantization;
- pure prefill metadata and randomized non-contiguous block-table correctness.

No global AITER switch is enabled. Decode, linear, RMSNorm, MHA, MoE, and GEMM
paths are unchanged by the AITER fallback flag.

Representative replay results:

- AITER 4K/4K: 48.90 ms to 36.36 ms, 25.50%, `close=True`;
- A3 4K/8K: 151.26 ms to 14.03 ms, 90.72%, `close=True`;
- A3 4K/16K: 351.18 ms to 31.75 ms, 90.96%, `close=True`.

All switches are import-time switches and require a service restart.
