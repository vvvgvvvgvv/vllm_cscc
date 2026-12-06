# gfx936 TunableOp M=1 Table

## Final use

The final service enables `VLLM_CSCC_GFX936_TUNABLEOP_CACHE` on the official
target when the target-generated table exists. The build packages the table
beside `vllm/env_override.py`; source-tree execution also discovers
`artifacts/qwen35_gemm_smoke_0.csv`. The table contains exactly five
Qwen3.5-27B TP=1, BF16, M=1 GEMM records.

The cached median sum improved from 1.2572 ms to 0.9106 ms (27.57%) on the
official gfx936/HIP environment. M=8-64 shapes are absent from the table and
retain PyTorch native algorithm selection.

## Validation and safety

`vllm/env_override.py` activates the table before importing PyTorch only when:

- `VLLM_CSCC_GFX936_TUNABLEOP_CACHE=1`;
- `/opt/hyhal` identifies the target image;
- an explicit `VLLM_CSCC_GFX936_TUNABLEOP_FILE` is an absolute valid pattern;
- the device-zero file exists.

The serving process disables online tuning and untuned-shape recording.
PyTorch's validators cover its version, HIP runtime, vendor BLAS, and device
architecture. The CSV contains no model weights, prompts, activations,
answers, tokens, or generated outputs.

Generation and A/B replay use:

```bash
python tools/cscc_tune_qwen35_decode_gemm.py --mode tune --output /absolute/path/qwen35_gemm_smoke_%d.csv --batch-rows 1 --shape-names mlp_gate_up,mlp_down,gdn_input_fused,full_attention_qkv,attention_output --force
python tools/cscc_tune_qwen35_decode_gemm.py --mode benchmark --output /absolute/path/qwen35_gemm_smoke_%d.csv --use-cache --batch-rows 1
```

Rollback requires setting the enable switch to `0` and restarting.
