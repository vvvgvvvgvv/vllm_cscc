#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare Qwen3.5 GQA6 prefill on vLLM, installed AITER, and A3."""

from __future__ import annotations

import argparse
import statistics
import time


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query-tokens", type=int, default=4096)
    parser.add_argument("--kv-tokens", type=int, default=4096)
    parser.add_argument(
        "--query-lengths",
        help="comma-separated per-sequence query lengths (overrides --query-tokens)",
    )
    parser.add_argument(
        "--kv-lengths",
        help="comma-separated per-sequence KV lengths (overrides --kv-tokens)",
    )
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--a3-num-warps", type=int, choices=(2, 4, 8), default=4
    )
    parser.add_argument(
        "--a3-num-stages", type=int, choices=(1, 2), default=1
    )
    return parser.parse_args()


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = fraction * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _measure(torch, fn, warmup: int, repeats: int) -> list[float]:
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


def main() -> int:
    args = _parse_args()
    query_lengths = (
        tuple(int(value) for value in args.query_lengths.split(","))
        if args.query_lengths
        else (args.query_tokens,)
    )
    kv_lengths = (
        tuple(int(value) for value in args.kv_lengths.split(","))
        if args.kv_lengths
        else (args.kv_tokens,)
    )
    if len(query_lengths) != len(kv_lengths):
        raise ValueError("--query-lengths and --kv-lengths must have equal lengths")
    if not query_lengths or any(length < 2 for length in query_lengths):
        raise ValueError("all query lengths must be at least 2")
    if sum(query_lengths) > 4096:
        raise ValueError("total query length must not exceed 4096")
    if any(kv < query for query, kv in zip(query_lengths, kv_lengths)):
        raise ValueError("each KV length must be at least its query length")
    if any(length > 32768 for length in kv_lengths):
        raise ValueError("all KV lengths must not exceed 32768")
    if args.block_size <= 0 or args.block_size % 16 != 0:
        raise ValueError("--block-size must be a positive multiple of 16")
    if args.warmup < 1 or args.repeats < 1:
        raise ValueError("--warmup and --repeats must be positive")

    import torch

    if not torch.cuda.is_available() or torch.version.hip is None:
        raise RuntimeError("this replay requires an AMD/HIP device")
    torch.cuda.set_device(args.device)
    device = torch.device("cuda", args.device)
    props = torch.cuda.get_device_properties(device)
    arch = getattr(props, "gcnArchName", "")
    if "gfx936" not in arch:
        raise RuntimeError(f"expected gfx936, found {arch or props.name}")

    from vllm.v1.attention.ops.triton_unified_attention import (
        unified_attention as vllm_unified_attention,
    )

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    query_tokens = sum(query_lengths)
    max_query_tokens = max(query_lengths)
    max_kv_tokens = max(kv_lengths)
    num_seqs = len(query_lengths)
    block_size = args.block_size
    blocks_per_seq = tuple(
        (length + block_size - 1) // block_size for length in kv_lengths
    )
    max_blocks_per_seq = max(blocks_per_seq)
    num_physical_blocks = sum(blocks_per_seq) * 2 + 3
    query = torch.randn(
        (query_tokens, 24, 256),
        dtype=torch.bfloat16,
        device=device,
    )
    kv_cache = torch.randn(
        (num_physical_blocks, 2, block_size, 4, 256),
        dtype=torch.bfloat16,
        device=device,
    )
    key_cache, value_cache = kv_cache.unbind(1)
    baseline_output = torch.empty(
        (query_tokens, 24, 256), dtype=torch.bfloat16, device=device
    )
    candidate_output = torch.empty_like(baseline_output)
    a3_output = torch.empty_like(baseline_output)
    cumulative_query_lengths = [0]
    for length in query_lengths:
        cumulative_query_lengths.append(cumulative_query_lengths[-1] + length)
    cu_seqlens_q = torch.tensor(
        cumulative_query_lengths, dtype=torch.int32, device=device
    )
    seqused_k = torch.tensor(kv_lengths, dtype=torch.int32, device=device)
    physical_blocks = torch.randperm(num_physical_blocks, device=device).to(
        torch.int32
    )
    block_table = torch.zeros(
        (num_seqs, max_blocks_per_seq), dtype=torch.int32, device=device
    )
    physical_offset = 0
    for seq_idx, num_blocks in enumerate(blocks_per_seq):
        block_table[seq_idx, :num_blocks] = physical_blocks[
            physical_offset : physical_offset + num_blocks
        ]
        physical_offset += num_blocks
    descale = torch.ones((num_seqs, 4), dtype=torch.float32, device=device)
    softmax_segm_output = torch.empty(
        (32, 24, 16, 256), dtype=torch.float32, device=device
    )
    softmax_segm_max = torch.empty((32, 24, 16), dtype=torch.float32, device=device)
    softmax_segm_expsum = torch.empty_like(softmax_segm_max)
    scale = 256**-0.5

    def run_baseline() -> None:
        vllm_unified_attention(
            q=query,
            k=key_cache,
            v=value_cache,
            out=baseline_output,
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=max_query_tokens,
            seqused_k=seqused_k,
            max_seqlen_k=max_kv_tokens,
            softmax_scale=scale,
            causal=True,
            window_size=(-1, -1),
            block_table=block_table,
            softcap=0,
            q_descale=None,
            k_descale=descale,
            v_descale=descale,
            seq_threshold_3D=32,
            num_par_softmax_segments=16,
            softmax_segm_output=softmax_segm_output,
            softmax_segm_max=softmax_segm_max,
            softmax_segm_expsum=softmax_segm_expsum,
        )

    aiter_unified_attention = None

    def run_candidate() -> None:
        assert aiter_unified_attention is not None
        aiter_unified_attention(
            q=query,
            k=key_cache,
            v=value_cache,
            out=candidate_output,
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=max_query_tokens,
            seqused_k=seqused_k,
            max_seqlen_k=max_kv_tokens,
            softmax_scale=scale,
            causal=True,
            alibi_slopes=None,
            window_size=(-1, -1),
            block_table=block_table,
            softcap=0,
            q_descale=None,
            k_descale=descale,
            v_descale=descale,
        )

    def run_a3() -> None:
        vllm_unified_attention(
            q=query,
            k=key_cache,
            v=value_cache,
            out=a3_output,
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=max_query_tokens,
            seqused_k=seqused_k,
            max_seqlen_k=max_kv_tokens,
            softmax_scale=scale,
            causal=True,
            window_size=(-1, -1),
            block_table=block_table,
            softcap=0,
            q_descale=None,
            k_descale=descale,
            v_descale=descale,
            seq_threshold_3D=32,
            num_par_softmax_segments=16,
            softmax_segm_output=softmax_segm_output,
            softmax_segm_max=softmax_segm_max,
            softmax_segm_expsum=softmax_segm_expsum,
            prefill_variant=1,
            prefill_num_warps=args.a3_num_warps,
            prefill_num_stages=args.a3_num_stages,
        )

    print("INTERNAL ATTENTION REPLAY ONLY - not an official benchmark")
    print("candidate=gfx936_qwen35_a3_paged_prefill_launch_tuning")
    print(
        f"a3_launch_config: num_warps={args.a3_num_warps}, "
        f"num_stages={args.a3_num_stages}"
    )
    print(f"device={props.name}, hip={torch.version.hip}, arch={arch}")
    print(
        f"shape: q={query_lengths}, kv={kv_lengths}, total_q={query_tokens}, "
        f"max_q={max_query_tokens}, max_kv={max_kv_tokens}, Hq=24, Hkv=4, "
        f"D=256, block={block_size}, dtype={query.dtype}"
    )
    print(
        "block_table_layout=scrambled, "
        f"logical_blocks={blocks_per_seq}, physical_blocks={num_physical_blocks}"
    )

    start = time.perf_counter()
    run_baseline()
    torch.cuda.synchronize()
    print(f"baseline_first_call_s={time.perf_counter() - start:.3f}")
    baseline_pre = _measure(torch, run_baseline, args.warmup, args.repeats)

    try:
        from aiter.ops.triton.unified_attention import (
            unified_attention as imported_aiter_unified_attention,
        )
    except (ImportError, OSError) as exc:
        raise RuntimeError("installed AITER unified attention is unavailable") from exc
    aiter_unified_attention = imported_aiter_unified_attention

    start = time.perf_counter()
    run_candidate()
    torch.cuda.synchronize()
    print(f"candidate_first_call_s={time.perf_counter() - start:.3f}")
    candidate = _measure(torch, run_candidate, args.warmup, args.repeats)

    start = time.perf_counter()
    run_a3()
    torch.cuda.synchronize()
    print(f"a3_first_call_s={time.perf_counter() - start:.3f}")
    a3 = _measure(torch, run_a3, args.warmup, args.repeats)
    baseline_post = _measure(torch, run_baseline, args.warmup, args.repeats)

    baseline_pre_median, baseline_pre_p95 = _summary(
        "baseline_pre_event_ms", baseline_pre
    )
    candidate_median, candidate_p95 = _summary("aiter_event_ms", candidate)
    a3_median, a3_p95 = _summary("a3_event_ms", a3)
    baseline_post_median, baseline_post_p95 = _summary(
        "baseline_post_event_ms", baseline_post
    )

    baseline_median = (baseline_pre_median + baseline_post_median) / 2
    baseline_p95 = (baseline_pre_p95 + baseline_post_p95) / 2
    aiter_improvement = 100 * (baseline_median - candidate_median) / baseline_median
    a3_baseline_improvement = 100 * (baseline_median - a3_median) / baseline_median
    a3_aiter_improvement = 100 * (candidate_median - a3_median) / candidate_median
    a3_aiter_p95_improvement = 100 * (candidate_p95 - a3_p95) / candidate_p95

    aiter_difference = (baseline_output.float() - candidate_output.float()).abs()
    aiter_close = torch.allclose(
        baseline_output.float(), candidate_output.float(), rtol=2e-2, atol=2e-2
    )
    a3_difference = (baseline_output.float() - a3_output.float()).abs()
    a3_close = torch.allclose(
        baseline_output.float(), a3_output.float(), rtol=2e-2, atol=2e-2
    )
    finite = bool(torch.isfinite(candidate_output).all())
    a3_finite = bool(torch.isfinite(a3_output).all())
    print(
        f"aiter_output_comparison: close={aiter_close}, "
        f"mean_abs={aiter_difference.mean().item():.8e}, "
        f"max_abs={aiter_difference.max().item():.8e}, finite={finite}"
    )
    print(
        f"a3_output_comparison: close={a3_close}, "
        f"mean_abs={a3_difference.mean().item():.8e}, "
        f"max_abs={a3_difference.max().item():.8e}, finite={a3_finite}"
    )
    print(
        f"outputs: baseline={tuple(baseline_output.shape)}/{baseline_output.dtype}, "
        f"aiter={tuple(candidate_output.shape)}/{candidate_output.dtype}, "
        f"a3={tuple(a3_output.shape)}/{a3_output.dtype}"
    )
    print(
        f"aiter_vs_baseline_median_improvement_percent={aiter_improvement:.2f}, "
        f"a3_vs_baseline_median_improvement_percent={a3_baseline_improvement:.2f}"
    )
    print(
        f"a3_vs_aiter_median_improvement_percent={a3_aiter_improvement:.2f}, "
        f"a3_vs_aiter_p95_improvement_percent={a3_aiter_p95_improvement:.2f}"
    )
    passed = (
        aiter_close
        and finite
        and a3_close
        and a3_finite
        and a3_aiter_improvement >= 15
        and a3_aiter_p95_improvement >= 10
    )
    print(f"prototype_gate={'PASS' if passed else 'FAIL'}")
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
