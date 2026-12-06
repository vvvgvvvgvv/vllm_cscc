# CSCC Qwen3.5-27B Submission Guide

This repository contains the complete source, build entry point, service
entry point, runtime configuration, verification tools, and technical report
for the gfx936 Qwen3.5-27B inference optimization submission.

## Requirement mapping

| Competition requirement | Submission artifact |
|---|---|
| Complete source code | Repository source under `vllm/`, `csrc/`, `cmake/`, and `setup.py` |
| Source compilation script | `build.sh` and `scripts/cscc_build.sh` |
| Reproducible service entry | `run.sh`, `scripts/cscc_serve.sh`, and `scripts/cscc_env.sh` |
| Complete technical report | `docs/cscc_technical_report.md` and the generated DOCX/PDF copies |
| Environment-variable documentation | `docs/cscc_environment_variables.md` |
| Optimization contribution table | `docs/cscc_optimization_summary.csv` |
| Submission integrity check | `scripts/cscc_verify_submission.sh` |
| Source-only packaging | `scripts/cscc_package.sh` |

## Target environment

- Accelerator architecture: `gfx936`
- Runtime: HIP/ROCm 6.3 target image
- Python: 3.10
- PyTorch: target-provided ROCm build
- Model: Qwen3.5-27B, BF16, tensor parallel size 1
- Server: vLLM OpenAI-compatible API, port 8001 by default

The build and run scripts intentionally use the evaluator's compiler,
PyTorch, HIP runtime, AITER installation, and vendor BLAS libraries. The final
archive must not contain a wheel, shared library, model checkpoint, build
directory, Triton cache, Python bytecode, or benchmark log.

## Build

From the repository root:

```bash
bash build.sh
```

The build script:

1. verifies that the active PyTorch has HIP support;
2. removes local build output so compilation starts from source;
3. builds one wheel with the target compiler and runtime;
4. validates the wheel as a ZIP archive and writes its SHA256;
5. installs the newly built wheel by default.

Set `CSCC_INSTALL_WHEEL=0` to build without installing. Set `MAX_JOBS` to
control parallel compilation.

## Target-generated TunableOp table

Before packaging, copy the table generated on the official target machine:

```bash
cp /path/on/target/qwen35_gemm_smoke_0.csv artifacts/
```

Expected destination:

```text
artifacts/qwen35_gemm_smoke_0.csv
```

This CSV is runtime selection data, not a precompiled library. It has five
M=1 GEMM records and no model weights, prompts, activations, answers, or
generated output. The service falls back to native vendor BLAS choices if the
file is absent, while the final packaging script fails closed so an incomplete
performance submission is not created accidentally.

## Run

Set the model path when it is not a sibling of the repository:

```bash
MODEL_PATH=/absolute/path/to/Qwen3.5-27B bash run.sh
```

Optional service settings:

```text
PORT=8001
SERVED_MODEL_NAME=Qwen3.5-27B
MAX_NUM_SEQS=128
MAX_NUM_BATCHED_TOKENS=4096
GPU_MEMORY_UTILIZATION=0.95
CSCC_RUNTIME_CACHE_ROOT=/tmp/vllm_cscc_cache
```

The exact optimization switches, values, gates, and rollback behavior are in
`docs/cscc_environment_variables.md`.

The official target bootstrap in `vllm/env_override.py` applies the same
validated values when the evaluator starts the fixed `vllm serve` command
directly instead of invoking `run.sh`.

## Verify and package

For a source-tree check that does not require the TunableOp artifact:

```bash
CSCC_REQUIRE_TUNABLEOP=0 bash scripts/cscc_verify_submission.sh
```

After adding the target-generated CSV, create the source-only archive:

```bash
bash scripts/cscc_package.sh
```

The packager creates `vllm_cscc_submission.tar.gz` next to the repository,
runs strict checks on the staged tree, and writes a SHA256 file. Inspect the
archive before upload:

```bash
tar -tzf ../vllm_cscc_submission.tar.gz | less
```

## Accuracy and reproducibility

The latest complete four-task accuracy run used the same model, tokenizer,
chat template, and generation semantics as the baseline:

| Dataset | Result |
|---|---:|
| hotpotqa | 77.96 |
| gov_report | 32.51 |
| retrieval_multi_point | 100.00 |
| aggregation_keyword_aggregation | 100.00 |

Kernel replays use randomized BF16 tensors and randomized non-contiguous block
tables. They are internal operator validation only; official throughput and
accuracy scripts remain the source of final service results.

## Source and integrity statement

The project is based on Apache-2.0 vLLM and calls the target-installed AITER
API behind strict runtime gates. Target-specific kernels, dispatch conditions,
benchmarks, and documentation in this submission were implemented and
validated in this repository. No benchmark answer, dataset-specific branch,
scheduler bypass, output cache, model-weight change, or precomputed inference
result is used.
