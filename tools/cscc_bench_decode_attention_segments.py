#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Sweep split-KV segment counts for Qwen3.5 decode attention on gfx936."""

from __future__ import annotations

import argparse
import gc
import statistics
import time
from collections.abc import Callable


BASELINE_SEGMENTS = 16
SEQ_THRESHOLD_3D = 32


def _csv_ints(value: str) -> tuple[int, ...]:
    try:
        values = tuple(int(item.strip()) for item in value.split(",") if item.strip())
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
        help="comma-separated context lengths",
    )
    parser.add_argument(
        "--batch-sizes",
        type=_csv_ints,
        default=(1, 8, 16, 32),
        help="comma-separated decode batch sizes (maximum 32)",
    )
    parser.add_argument(
        "--segments",
        type=_csv_ints,
        default=(8, 16, 32, 64),
        help="comma-separated split-KV segment counts",
    )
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


def _summary(name: str, values: list[float]) -> tuple[float, float]:
    median = statistics.median(values)
    p95 = _percentile(values, 0.95)
    print(
        f"{name}: mean={statistics.mean(values):.4f}, "
        f"median={median:.4f}, p95={p95:.4f}, "
        f"min={min(values):.4f}, max={max(values):.4f}, "
        f"repeats={len(values)}"
    )
    return median, p95


def _validate_args(args: argparse.Namespace) -> None:
    if any(tokens < 1 or tokens > 32768 for tokens in args.kv_tokens):
        raise ValueError("--kv-tokens values must be in [1, 32768]")
    if any(batch < 1 or batch > SEQ_THRESHOLD_3D for batch in args.batch_sizes):
        raise ValueError("--batch-sizes values must be in [1, 32]")
    if BASELINE_SEGMENTS not in args.segments:
        raise ValueError("--segments must include the 16-segment baseline")
    if any(segment < 1 or segment & (segment - 1) for segment in args.segments):
        raise ValueError("--segments values must be positive powers of two")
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

    segment_values = tuple(dict.fromkeys(args.segments))
    kv_token_values = tuple(dict.fromkeys(args.kv_tokens))
    batch_values = tuple(dict.fromkeys(args.batch_sizes))
    aggregate_median = {segment: 0.0 for segment in segment_values}
    aggregate_p95 = {segment: 0.0 for segment in segment_values}
    worst_improvement = {segment: float("inf") for segment in segment_values}
    all_correct = {segment: True for segment in segment_values}
    case_count = 0

    print("INTERNAL ATTENTION REPLAY ONLY - not an official benchmark")
    print("candidate=gfx936_qwen35_decode_split_kv_segments")
    print(f"device={props.name}, hip={torch.version.hip}, arch={arch}")
    print(
        f"layout: Hq=24, Hkv=4, D=256, block={args.block_size}, "
        f"dtype=torch.bfloat16, q_per_seq=1, seq_threshold_3D={SEQ_THRESHOLD_3D}"
    )
    print(
        f"sweep: kv_tokens={kv_token_values}, batch_sizes={batch_values}, "
        f"segments={segment_values}"
    )

    for kv_tokens in kv_token_values:
        blocks_per_seq = (kv_tokens + args.block_size - 1) // args.block_size
        for batch_size in batch_values:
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

            outputs: dict[int, torch.Tensor] = {}
            workspaces: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
            runners: dict[int, Callable[[], None]] = {}

            for segment in segment_values:
                output = torch.empty_like(query)
                segm_output = torch.empty(
                    (SEQ_THRESHOLD_3D, 24, segment, 256),
                    dtype=torch.float32,
                    device=device,
                )
                segm_max = torch.empty(
                    (SEQ_THRESHOLD_3D, 24, segment),
                    dtype=torch.float32,
                    device=device,
                )
                segm_expsum = torch.empty_like(segm_max)
                outputs[segment] = output
                workspaces[segment] = (segm_output, segm_max, segm_expsum)

                def run(
                    segment: int = segment,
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
                        num_par_softmax_segments=segment,
                        softmax_segm_output=segm_output,
                        softmax_segm_max=segm_max,
                        softmax_segm_expsum=segm_expsum,
                    )

                runners[segment] = run

            for segment in segment_values:
                start = time.perf_counter()
                runners[segment]()
                torch.cuda.synchronize()
                print(
                    f"segments={segment}, "
                    f"first_call_s={time.perf_counter() - start:.3f}"
                )

            baseline_pre_values = _measure(
                torch,
                runners[BASELINE_SEGMENTS],
                args.warmup,
                args.repeats,
            )
            baseline_pre_median, baseline_pre_p95 = _summary(
                "baseline_pre_event_ms", baseline_pre_values
            )

            candidate_stats: dict[int, tuple[float, float]] = {}
            for segment in segment_values:
                if segment == BASELINE_SEGMENTS:
                    continue
                values = _measure(
                    torch,
                    runners[segment],
                    args.warmup,
                    args.repeats,
                )
                candidate_stats[segment] = _summary(
                    f"segments_{segment}_event_ms", values
                )

            baseline_post_values = _measure(
                torch,
                runners[BASELINE_SEGMENTS],
                args.warmup,
                args.repeats,
            )
            baseline_post_median, baseline_post_p95 = _summary(
                "baseline_post_event_ms", baseline_post_values
            )
            baseline_median = (baseline_pre_median + baseline_post_median) / 2
            baseline_p95 = (baseline_pre_p95 + baseline_post_p95) / 2
            aggregate_median[BASELINE_SEGMENTS] += baseline_median
            aggregate_p95[BASELINE_SEGMENTS] += baseline_p95

            baseline_float = outputs[BASELINE_SEGMENTS].float()
            for segment in segment_values:
                if segment == BASELINE_SEGMENTS:
                    continue
                median, p95 = candidate_stats[segment]
                aggregate_median[segment] += median
                aggregate_p95[segment] += p95
                improvement = 100 * (baseline_median - median) / baseline_median
                p95_improvement = 100 * (baseline_p95 - p95) / baseline_p95
                worst_improvement[segment] = min(
                    worst_improvement[segment], improvement
                )

                candidate_float = outputs[segment].float()
                difference = (baseline_float - candidate_float).abs()
                relative = difference / baseline_float.abs().clamp_min(1e-6)
                close = torch.allclose(
                    baseline_float, candidate_float, rtol=2e-2, atol=2e-2
                )
                finite = bool(torch.isfinite(candidate_float).all())
                exact_fraction = (difference == 0).float().mean().item()
                all_correct[segment] &= bool(close and finite)
                print(
                    f"segments_result: segments={segment}, close={close}, "
                    f"finite={finite}, mean_abs={difference.mean().item():.8e}, "
                    f"max_abs={difference.max().item():.8e}, "
                    f"max_rel={relative.max().item():.8e}, "
                    f"exact_fraction={exact_fraction:.6f}, "
                    f"median_improvement_percent={improvement:.2f}, "
                    f"p95_improvement_percent={p95_improvement:.2f}"
                )

            case_count += 1
            del runners, workspaces, outputs
            del query, kv_cache, key_cache, value_cache
            del cu_seqlens_q, seqused_k, block_table, descale, baseline_float
            gc.collect()
            torch.cuda.empty_cache()

    baseline_median_sum = aggregate_median[BASELINE_SEGMENTS]
    baseline_p95_sum = aggregate_p95[BASELINE_SEGMENTS]
    eligible: list[tuple[float, int]] = []
    print(f"aggregate_cases={case_count}")
    for segment in segment_values:
        if segment == BASELINE_SEGMENTS:
            print(
                f"aggregate: segments={segment}, baseline=True, "
                f"median_sum_ms={baseline_median_sum:.4f}, "
                f"p95_sum_ms={baseline_p95_sum:.4f}"
            )
            continue
        median_improvement = (
            100
            * (baseline_median_sum - aggregate_median[segment])
            / baseline_median_sum
        )
        p95_improvement = (
            100 * (baseline_p95_sum - aggregate_p95[segment]) / baseline_p95_sum
        )
        print(
            f"aggregate: segments={segment}, correct={all_correct[segment]}, "
            f"median_sum_ms={aggregate_median[segment]:.4f}, "
            f"p95_sum_ms={aggregate_p95[segment]:.4f}, "
            f"median_improvement_percent={median_improvement:.2f}, "
            f"p95_improvement_percent={p95_improvement:.2f}, "
            f"worst_case_improvement_percent={worst_improvement[segment]:.2f}"
        )
        if all_correct[segment]:
            eligible.append((aggregate_median[segment], segment))

    if not eligible:
        print("winner_segments=NONE")
        print("prototype_gate=FAIL")
        return 2

    _, winner = min(eligible)
    winner_improvement = (
        100
        * (baseline_median_sum - aggregate_median[winner])
        / baseline_median_sum
    )
    passed = winner_improvement >= 3.0 and worst_improvement[winner] >= -5.0
    print(
        f"winner_segments={winner}, "
        f"winner_median_improvement_percent={winner_improvement:.2f}"
    )
    print(f"prototype_gate={'PASS' if passed else 'FAIL'}")
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
