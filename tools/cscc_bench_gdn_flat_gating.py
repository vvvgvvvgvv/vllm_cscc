#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare contiguous and stride-aware Qwen3.5 GDN gating on gfx936."""

from __future__ import annotations

import argparse
import os
import statistics
import time
from collections.abc import Callable


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=4096)
    parser.add_argument("--heads", type=int, default=48)
    parser.add_argument("--packed-width", type=int, default=16480)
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


def _measure(torch, fn: Callable[[], object], warmup: int, repeats: int) -> list[float]:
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
        f"{name}: mean={statistics.mean(values):.4f}, median={median:.4f}, "
        f"p95={p95:.4f}, min={min(values):.4f}, max={max(values):.4f}, "
        f"repeats={len(values)}"
    )
    return median, p95


def main() -> int:
    args = _parse_args()
    if args.tokens != 4096 or args.heads != 48:
        raise ValueError("the service gate requires --tokens 4096 --heads 48")
    if args.packed_width < args.heads * 2:
        raise ValueError("--packed-width must hold both a and b slices")
    if args.warmup < 1 or args.repeats < 1:
        raise ValueError("--warmup and --repeats must be positive")

    os.environ["VLLM_CSCC_GDN_STRIDED_FLAT_GATING"] = "1"
    import torch

    if not torch.cuda.is_available() or torch.version.hip is None:
        raise RuntimeError("this replay requires an AMD/HIP device")
    torch.cuda.set_device(args.device)
    device = torch.device("cuda", args.device)
    props = torch.cuda.get_device_properties(device)
    arch = getattr(props, "gcnArchName", "")
    if "gfx936" not in arch:
        raise RuntimeError(f"expected gfx936, found {arch or props.name}")

    from vllm.model_executor.models.qwen3_next import fused_gdn_gating

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    packed = torch.randn(
        (args.tokens, args.packed_width), dtype=torch.bfloat16, device=device
    )
    b = packed[:, -2 * args.heads : -args.heads]
    a = packed[:, -args.heads :]
    A_log = torch.randn((args.heads,), dtype=torch.float32, device=device)
    dt_bias = torch.randn((args.heads,), dtype=torch.float32, device=device)

    def run_baseline():
        return fused_gdn_gating(A_log, a.contiguous(), b.contiguous(), dt_bias)

    def run_candidate():
        return fused_gdn_gating(A_log, a, b, dt_bias)

    print("INTERNAL GDN REPLAY ONLY - not an official benchmark")
    print("candidate=gfx936_qwen35_stride_aware_flat_gating")
    print(f"device={props.name}, hip={torch.version.hip}, arch={arch}")
    print(
        f"shape: tokens={args.tokens}, heads={args.heads}, "
        f"packed_width={args.packed_width}, dtype=torch.bfloat16, "
        f"a_stride={a.stride()}, b_stride={b.stride()}"
    )

    start = time.perf_counter()
    baseline_output = run_baseline()
    torch.cuda.synchronize()
    print(f"baseline_first_call_s={time.perf_counter() - start:.3f}")
    start = time.perf_counter()
    candidate_output = run_candidate()
    torch.cuda.synchronize()
    print(f"candidate_first_call_s={time.perf_counter() - start:.3f}")

    baseline_pre = _measure(torch, run_baseline, args.warmup, args.repeats)
    candidate = _measure(torch, run_candidate, args.warmup, args.repeats)
    baseline_post = _measure(torch, run_baseline, args.warmup, args.repeats)
    baseline_pre_median, baseline_pre_p95 = _summary(
        "baseline_pre_event_ms", baseline_pre
    )
    candidate_median, candidate_p95 = _summary("candidate_event_ms", candidate)
    baseline_post_median, baseline_post_p95 = _summary(
        "baseline_post_event_ms", baseline_post
    )
    baseline_median = (baseline_pre_median + baseline_post_median) / 2
    baseline_p95 = (baseline_pre_p95 + baseline_post_p95) / 2

    all_close = True
    for name, baseline_tensor, candidate_tensor in zip(
        ("g", "beta"), baseline_output, candidate_output, strict=True
    ):
        difference = (baseline_tensor.float() - candidate_tensor.float()).abs()
        close = torch.allclose(
            baseline_tensor.float(), candidate_tensor.float(), rtol=1e-5, atol=1e-6
        )
        finite = bool(torch.isfinite(candidate_tensor).all())
        all_close &= bool(close and finite)
        print(
            f"{name}_comparison: close={close}, finite={finite}, "
            f"mean_abs={difference.mean().item():.8e}, "
            f"max_abs={difference.max().item():.8e}"
        )

    median_improvement = 100 * (baseline_median - candidate_median) / baseline_median
    p95_improvement = 100 * (baseline_p95 - candidate_p95) / baseline_p95
    passed = all_close and median_improvement >= 5.0 and p95_improvement >= 0.0
    print(
        f"median_improvement_percent={median_improvement:.2f}, "
        f"p95_improvement_percent={p95_improvement:.2f}"
    )
    print(f"prototype_gate={'PASS' if passed else 'FAIL'}")
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
