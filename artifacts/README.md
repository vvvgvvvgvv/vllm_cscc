# Target-generated runtime data

Place the target-generated TunableOp table here before packaging:

```text
artifacts/qwen35_gemm_smoke_0.csv
```

To include the table in a wheel, place an identical copy at
`vllm/qwen35_gemm_smoke_0.csv` before building. The runtime discovers the
packaged copy or the table under `artifacts/` on the target environment.
The public checkout provides the generator; generate the table on the target
before reproducing runs that use TunableOp.

The file is generated on the official gfx936/HIP environment by
`tools/cscc_tune_qwen35_decode_gemm.py`. It contains five M=1 GEMM shape keys,
runtime validators, selected vendor BLAS algorithm identifiers, and measured
operator times. It does not contain model weights, prompts, answers,
activations, or generated outputs.

`scripts/cscc_package.sh` deliberately refuses to create the final archive
when this file is missing.
