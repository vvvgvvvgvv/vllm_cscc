#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate or replay a local TunableOp table for Qwen3.5-27B GEMMs.

This is an internal operator preflight, not an official throughput benchmark.
It never loads model weights; random tensors are allocated one shape at a time.
"""

from __future__ import annotations

import argparse
import gc
import os
import statistics
import time
from pathlib import Path


# Shapes follow the current TP=1 Qwen3.5-27B packed linear layers. They are
# intentionally listed here instead of importing the model or checkpoint.
SHAPES = (
    ("mlp_gate_up", 34816, 5120),
    ("mlp_down", 5120, 17408),
    ("gdn_input_fused", 16480, 5120),
    ("full_attention_qkv", 14336, 5120),
    ("attention_output", 5120, 6144),
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("tune", "benchmark"), required=True)
    parser.add_argument(
        "--output",
        required=True,
        help="Absolute cache filename or per-device pattern containing %%d.",
    )
    parser.add_argument("--use-cache", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--batch-rows",
        default="1",
        help="Comma-separated GEMM M dimensions, for example 1,2048,4096.",
    )
    parser.add_argument(
        "--shape-names",
        default=",".join(name for name, _, _ in SHAPES),
        help="Comma-separated shape names to tune or benchmark.",
    )
    return parser.parse_args()


def _device_cache_path(pattern: str, device: int) -> Path:
    try:
        value = pattern % device if "%" in pattern else pattern
    except (TypeError, ValueError) as exc:
        raise ValueError("--output has an invalid percent-format pattern") from exc
    path = Path(value)
    if not path.is_absolute():
        raise ValueError("--output must be an absolute path")
    return path


def _configure_environment(args: argparse.Namespace, cache_path: Path) -> None:
    if args.mode == "tune":
        if cache_path.exists():
            if not args.force:
                raise FileExistsError(
                    f"cache already exists: {cache_path}; pass --force to replace it"
                )
            cache_path.unlink()
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        os.environ["PYTORCH_TUNABLEOP_ENABLED"] = "1"
        os.environ["PYTORCH_TUNABLEOP_TUNING"] = "1"
        # TunableOp writes newly tuned results only when untuned-recording is
        # disabled. Enabling both modes performs the tuning but suppresses the
        # results CSV on the target PyTorch build.
        os.environ["PYTORCH_TUNABLEOP_RECORD_UNTUNED"] = "0"
    elif args.use_cache:
        if not cache_path.is_file():
            raise FileNotFoundError(f"cache does not exist: {cache_path}")
        os.environ["PYTORCH_TUNABLEOP_ENABLED"] = "1"
        os.environ["PYTORCH_TUNABLEOP_TUNING"] = "0"
        os.environ["PYTORCH_TUNABLEOP_RECORD_UNTUNED"] = "0"
    else:
        os.environ["PYTORCH_TUNABLEOP_ENABLED"] = "0"
        os.environ["PYTORCH_TUNABLEOP_TUNING"] = "0"
        os.environ["PYTORCH_TUNABLEOP_RECORD_UNTUNED"] = "0"
    os.environ["PYTORCH_TUNABLEOP_FILENAME"] = args.output


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = fraction * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _parse_batch_rows(value: str) -> tuple[int, ...]:
    try:
        rows = tuple(dict.fromkeys(int(item.strip()) for item in value.split(",")))
    except ValueError as exc:
        raise ValueError("--batch-rows must contain comma-separated integers") from exc
    if not rows or any(row < 1 for row in rows):
        raise ValueError("--batch-rows values must be positive")
    return rows


def _select_shapes(value: str) -> tuple[tuple[str, int, int], ...]:
    items = (item.strip() for item in value.split(","))
    names = tuple(dict.fromkeys(item for item in items if item))
    available = {shape[0]: shape for shape in SHAPES}
    unknown = tuple(name for name in names if name not in available)
    if not names or unknown:
        choices = ",".join(available)
        raise ValueError(
            f"--shape-names must select from {choices}; unknown={unknown or 'NONE'}"
        )
    return tuple(available[name] for name in names)


def main() -> None:
    args = _parse_args()
    if args.warmup < 1 or args.repeats < 1:
        raise ValueError("--warmup and --repeats must be positive")
    if args.mode == "tune" and args.use_cache:
        raise ValueError("--use-cache is valid only with --mode benchmark")
    batch_rows = _parse_batch_rows(args.batch_rows)
    shapes = _select_shapes(args.shape_names)

    cache_path = _device_cache_path(args.output, args.device)
    _configure_environment(args, cache_path)

    # TunableOp reads its environment during torch initialization.
    import torch
    import torch.nn.functional as F

    if not torch.cuda.is_available() or torch.version.hip is None:
        raise RuntimeError("this tool requires an AMD/HIP device")
    torch.cuda.set_device(args.device)
    device = torch.device("cuda", args.device)
    props = torch.cuda.get_device_properties(device)
    arch = getattr(props, "gcnArchName", "")
    if "gfx936" not in arch:
        raise RuntimeError(f"expected gfx936, found {arch or props.name}")

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    print("INTERNAL GEMM TUNING/PREFLIGHT ONLY - not an official benchmark")
    print(
        f"mode={args.mode}, use_cache={args.use_cache}, device={props.name}, "
        f"hip={torch.version.hip}, arch={arch}, cache={cache_path}, "
        f"batch_rows={batch_rows}, shape_names={tuple(shape[0] for shape in shapes)}"
    )

    benchmark_medians: list[float] = []
    benchmark_medians_by_rows = {rows: [] for rows in batch_rows}
    for index, (name, output_features, input_features) in enumerate(shapes):
        generator = torch.Generator(device=device)
        generator.manual_seed(args.seed + index)
        weight = torch.randn(
            (output_features, input_features),
            dtype=torch.bfloat16,
            device=device,
            generator=generator,
        )

        for row_index, rows in enumerate(batch_rows):
            generator.manual_seed(args.seed + index * 100 + row_index)
            x = torch.randn(
                (rows, input_features),
                dtype=torch.bfloat16,
                device=device,
                generator=generator,
            )

            with torch.inference_mode():
                first_start = time.perf_counter()
                output = F.linear(x, weight)
                torch.cuda.synchronize(device)
                first_seconds = time.perf_counter() - first_start

                if args.mode == "benchmark":
                    for _ in range(args.warmup):
                        output = F.linear(x, weight)
                    torch.cuda.synchronize(device)

                    timings: list[float] = []
                    for _ in range(args.repeats):
                        start = torch.cuda.Event(enable_timing=True)
                        end = torch.cuda.Event(enable_timing=True)
                        start.record()
                        output = F.linear(x, weight)
                        end.record()
                        end.synchronize()
                        timings.append(start.elapsed_time(end))
                    median_ms = statistics.median(timings)
                    benchmark_medians.append(median_ms)
                    benchmark_medians_by_rows[rows].append(median_ms)
                    print(
                        f"shape={name}:M{rows}:N{output_features}:K{input_features}, "
                        f"first_s={first_seconds:.3f}, "
                        f"mean_ms={statistics.mean(timings):.4f}, "
                        f"median_ms={median_ms:.4f}, "
                        f"p95_ms={_percentile(timings, 0.95):.4f}, "
                        f"finite={bool(torch.isfinite(output).all())}, "
                        f"checksum={output.float().abs().mean().item():.8f}"
                    )
                else:
                    print(
                        f"tuned={name}:M{rows}:N{output_features}:K{input_features}, "
                        f"first_s={first_seconds:.3f}, "
                        f"finite={bool(torch.isfinite(output).all())}"
                    )

            del output, x
            gc.collect()
            torch.cuda.empty_cache()
        del weight
        gc.collect()
        torch.cuda.empty_cache()

    if args.mode == "tune":
        tunable = torch.cuda.tunable
        actual_cache_path = Path(tunable.get_filename())
        results_count = len(tunable.get_results())
        expected_results = len(shapes) * len(batch_rows)
        if actual_cache_path != cache_path:
            raise RuntimeError(
                "TunableOp resolved an unexpected cache path: "
                f"expected {cache_path}, found {actual_cache_path}"
            )
        if not actual_cache_path.is_file():
            raise RuntimeError(
                f"TunableOp did not create its results cache: {actual_cache_path}"
            )
        if results_count < expected_results:
            raise RuntimeError(
                "TunableOp produced fewer results than requested: "
                f"expected at least {expected_results}, found {results_count}"
            )
        print(
            f"cache_written={actual_cache_path}, "
            f"results={results_count}, expected={expected_results}"
        )
    else:
        for rows, medians in benchmark_medians_by_rows.items():
            print(f"benchmark_M{rows}_median_sum_ms={sum(medians):.4f}")
        print(f"benchmark_median_sum_ms={sum(benchmark_medians):.4f}")


if __name__ == "__main__":
    main()
