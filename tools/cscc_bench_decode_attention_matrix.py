#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare Qwen3.5 decode segment policies and block-table loads on gfx936."""

from __future__ import annotations

import argparse
import gc
import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass


SEQ_THRESHOLD_3D = 32


@dataclass(frozen=True)
class Config:
    name: str
    segments: int
    adaptive: bool
    scalar_block_table: bool


CONFIGS = (
    Config("fixed16_vector", 16, False, False),
    Config("fixed16_scalar", 16, False, True),
    Config("fixed32_vector", 32, False, False),
    Config("fixed32_scalar", 32, False, True),
    Config("adaptive_vector", 32, True, False),
    Config("adaptive_scalar", 32, True, True),
)
BASELINE_NAME = "adaptive_vector"
CANDIDATE_NAME = "adaptive_scalar"


def _csv_ints(value: str) -> tuple[int, ...]:
    try:
        items = (item.strip() for item in value.split(","))
        values = tuple(dict.fromkeys(int(item) for item in items if item))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from exc
    if not values:
        raise argparse.ArgumentTypeError("at least one integer is required")
    return values


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--kv-tokens",
        type=_csv_ints,
        default=(4096, 8192, 16384, 32768),
    )
    parser.add_argument("--batch-sizes", type=_csv_ints, default=(1, 8, 16, 32))
    parser.add_argument("--block-size", type=int, default=784)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = fraction * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _measure(torch, fn: Callable[[], None], warmup: int, repeats: int) -> list[float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    timings: list[float] = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        timings.append(start.elapsed_time(end))
    return timings


def _summarize(values: list[float]) -> tuple[float, float]:
    return statistics.median(values), _percentile(values, 0.95)


def _validate_args(args: argparse.Namespace) -> None:
    if any(tokens < 1 or tokens > 32768 for tokens in args.kv_tokens):
        raise ValueError("--kv-tokens values must be in [1, 32768]")
    if any(batch < 1 or batch > SEQ_THRESHOLD_3D for batch in args.batch_sizes):
        raise ValueError("--batch-sizes values must be in [1, 32]")
    if args.block_size <= 0 or args.block_size % 16 != 0:
        raise ValueError("--block-size must be a positive multiple of 16")
    if args.warmup < 1 or args.repeats < 1:
        raise ValueError("--warmup and --repeats must be positive")


def main() -> int:
    args = _parse_args()
    _validate_args(args)

    import torch

    if not torch.cuda.is_available() or torch.version.hip is None:
        raise RuntimeError("this replay requires an AMD/HIP device")
    torch.cuda.set_device(args.device)
    device = torch.device("cuda", args.device)
    props = torch.cuda.get_device_properties(device)
    arch = getattr(props, "gcnArchName", "")
    if "gfx936" not in arch:
        raise RuntimeError(f"expected gfx936, found {arch or props.name}")

    from vllm.v1.attention.ops.triton_unified_attention import unified_attention

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    aggregate_median = {config.name: 0.0 for config in CONFIGS}
    aggregate_p95 = {config.name: 0.0 for config in CONFIGS}
    worst_candidate_improvement = float("inf")
    all_correct = {config.name: True for config in CONFIGS}
    case_count = 0

    print("INTERNAL ATTENTION REPLAY ONLY - not an official benchmark")
    print("candidate=gfx936_qwen35_decode_segment_block_table_matrix")
    print(f"device={props.name}, hip={torch.version.hip}, arch={arch}")
    print(
        f"layout: Hq=24, Hkv=4, D=256, block={args.block_size}, "
        "dtype=torch.bfloat16, q_per_seq=1, block_table=scrambled"
    )
    print(f"configs={','.join(config.name for config in CONFIGS)}")

    for kv_tokens in args.kv_tokens:
        blocks_per_seq = (kv_tokens + args.block_size - 1) // args.block_size
        for batch_size in args.batch_sizes:
            total_blocks = batch_size * blocks_per_seq
            kv_cache_mib = (
                total_blocks * 2 * args.block_size * 4 * 256 * 2 / (1024**2)
            )
            print(
                f"case: batch={batch_size}, kv={kv_tokens}, "
                f"blocks_per_seq={blocks_per_seq}, kv_cache_mib={kv_cache_mib:.1f}"
            )

            query = torch.randn(
                (batch_size, 24, 256), dtype=torch.bfloat16, device=device
            )
            kv_cache = torch.randn(
                (total_blocks, 2, args.block_size, 4, 256),
                dtype=torch.bfloat16,
                device=device,
            )
            key_cache, value_cache = kv_cache.unbind(1)
            cu_seqlens_q = torch.arange(
                batch_size + 1, dtype=torch.int32, device=device
            )
            seqused_k = torch.full(
                (batch_size,), kv_tokens, dtype=torch.int32, device=device
            )
            block_table = torch.randperm(
                total_blocks, dtype=torch.int32, device=device
            ).view(batch_size, blocks_per_seq)
            descale = torch.ones(
                (batch_size, 4), dtype=torch.float32, device=device
            )

            outputs: dict[str, torch.Tensor] = {}
            workspaces: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
            runners: dict[str, Callable[[], None]] = {}
            for config in CONFIGS:
                output = torch.empty_like(query)
                segm_output = torch.empty(
                    (SEQ_THRESHOLD_3D, 24, config.segments, 256),
                    dtype=torch.float32,
                    device=device,
                )
                segm_max = torch.empty(
                    (SEQ_THRESHOLD_3D, 24, config.segments),
                    dtype=torch.float32,
                    device=device,
                )
                segm_expsum = torch.empty_like(segm_max)
                outputs[config.name] = output
                workspaces[config.name] = (segm_output, segm_max, segm_expsum)

                def run(
                    config: Config = config,
                    output: torch.Tensor = output,
                    segm_output: torch.Tensor = segm_output,
                    segm_max: torch.Tensor = segm_max,
                    segm_expsum: torch.Tensor = segm_expsum,
                ) -> None:
                    unified_attention(
                        q=query,
                        k=key_cache,
                        v=value_cache,
                        out=output,
                        cu_seqlens_q=cu_seqlens_q,
                        max_seqlen_q=1,
                        seqused_k=seqused_k,
                        max_seqlen_k=kv_tokens,
                        softmax_scale=256**-0.5,
                        causal=True,
                        window_size=(-1, -1),
                        block_table=block_table,
                        softcap=0,
                        q_descale=None,
                        k_descale=descale,
                        v_descale=descale,
                        seq_threshold_3D=SEQ_THRESHOLD_3D,
                        num_par_softmax_segments=config.segments,
                        softmax_segm_output=segm_output,
                        softmax_segm_max=segm_max,
                        softmax_segm_expsum=segm_expsum,
                        adaptive_segments=config.adaptive,
                        scalar_block_table=config.scalar_block_table,
                    )

                runners[config.name] = run

            for config in CONFIGS:
                start = time.perf_counter()
                runners[config.name]()
                torch.cuda.synchronize()
                print(
                    f"first_call: config={config.name}, "
                    f"seconds={time.perf_counter() - start:.3f}"
                )

            baseline_pre = _measure(
                torch, runners[BASELINE_NAME], args.warmup, args.repeats
            )
            stats: dict[str, tuple[float, float]] = {}
            for config in CONFIGS:
                if config.name == BASELINE_NAME:
                    continue
                values = _measure(
                    torch, runners[config.name], args.warmup, args.repeats
                )
                stats[config.name] = _summarize(values)
            baseline_post = _measure(
                torch, runners[BASELINE_NAME], args.warmup, args.repeats
            )
            baseline_pre_median, baseline_pre_p95 = _summarize(baseline_pre)
            baseline_post_median, baseline_post_p95 = _summarize(baseline_post)
            baseline_median = (baseline_pre_median + baseline_post_median) / 2
            baseline_p95 = (baseline_pre_p95 + baseline_post_p95) / 2
            stats[BASELINE_NAME] = (baseline_median, baseline_p95)

            baseline_float = outputs[BASELINE_NAME].float()
            case_winner = min(stats, key=lambda name: stats[name][0])
            print(
                f"case_baseline: median_ms={baseline_median:.4f}, "
                f"p95_ms={baseline_p95:.4f}, winner={case_winner}"
            )
            for config in CONFIGS:
                median, p95 = stats[config.name]
                aggregate_median[config.name] += median
                aggregate_p95[config.name] += p95
                difference = (baseline_float - outputs[config.name].float()).abs()
                close = torch.allclose(
                    baseline_float,
                    outputs[config.name].float(),
                    rtol=2e-2,
                    atol=2e-2,
                )
                finite = bool(torch.isfinite(outputs[config.name]).all())
                all_correct[config.name] &= bool(close and finite)
                improvement = 100 * (baseline_median - median) / baseline_median
                if config.name == CANDIDATE_NAME:
                    worst_candidate_improvement = min(
                        worst_candidate_improvement, improvement
                    )
                print(
                    f"config_result: config={config.name}, close={close}, "
                    f"finite={finite}, median_ms={median:.4f}, p95_ms={p95:.4f}, "
                    f"mean_abs={difference.mean().item():.8e}, "
                    f"max_abs={difference.max().item():.8e}, "
                    f"vs_adaptive_vector_percent={improvement:.2f}"
                )

            case_count += 1
            del runners, workspaces, outputs, baseline_float
            del query, kv_cache, key_cache, value_cache
            del cu_seqlens_q, seqused_k, block_table, descale
            gc.collect()
            torch.cuda.empty_cache()

    print(f"aggregate_cases={case_count}")
    baseline_median_sum = aggregate_median[BASELINE_NAME]
    baseline_p95_sum = aggregate_p95[BASELINE_NAME]
    for config in CONFIGS:
        median_improvement = (
            100
            * (baseline_median_sum - aggregate_median[config.name])
            / baseline_median_sum
        )
        p95_improvement = (
            100
            * (baseline_p95_sum - aggregate_p95[config.name])
            / baseline_p95_sum
        )
        print(
            f"aggregate: config={config.name}, correct={all_correct[config.name]}, "
            f"median_sum_ms={aggregate_median[config.name]:.4f}, "
            f"p95_sum_ms={aggregate_p95[config.name]:.4f}, "
            f"median_improvement_percent={median_improvement:.2f}, "
            f"p95_improvement_percent={p95_improvement:.2f}"
        )

    candidate_improvement = (
        100
        * (baseline_median_sum - aggregate_median[CANDIDATE_NAME])
        / baseline_median_sum
    )
    candidate_p95_improvement = (
        100
        * (baseline_p95_sum - aggregate_p95[CANDIDATE_NAME])
        / baseline_p95_sum
    )
    passed = (
        all_correct[CANDIDATE_NAME]
        and candidate_improvement >= 0.5
        and candidate_p95_improvement >= 0.0
        and worst_candidate_improvement >= -2.0
    )
    print(
        f"adaptive_scalar_improvement_percent={candidate_improvement:.2f}, "
        f"adaptive_scalar_p95_improvement_percent={candidate_p95_improvement:.2f}, "
        f"worst_case_improvement_percent={worst_candidate_improvement:.2f}"
    )
    print(f"prototype_gate={'PASS' if passed else 'FAIL'}")
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
