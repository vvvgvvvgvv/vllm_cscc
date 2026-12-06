# SPDX-License-Identifier: Apache-2.0
"""Internal AMD/DCU replay for the Qwen3.5 GDN chunk_delta_h path.

This is not an official benchmark and must not be used to report TTFT, TPOT,
throughput, or accuracy. It isolates the existing FLA wrapper with the shape
seen in the 4096-token Qwen3.5 prefill path so kernel work can be profiled
without loading model weights or starting the OpenAI server.
"""

from __future__ import annotations

import argparse
import statistics
import time
from collections.abc import Iterable

import torch

from vllm.model_executor.layers.fla.ops.chunk_delta_h import (
    chunk_gated_delta_rule_fwd_h,
    chunk_gated_delta_rule_fwd_kernel_h_blockdim64,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=4096)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--service-warmup",
        action="store_true",
        help="Prime the shared autotune key with T=16,32,64 before T=4096.",
    )
    parser.add_argument(
        "--state-dtype",
        choices=("bf16", "fp32"),
        default="bf16",
        help="Match the online mamba SSM cache dtype.",
    )
    return parser.parse_args()


def _unwrap_kernel_chain(kernel: object) -> Iterable[tuple[int, object]]:
    seen: set[int] = set()
    depth = 0
    current: object | None = kernel
    while current is not None and id(current) not in seen and depth < 8:
        seen.add(id(current))
        yield depth, current
        current = getattr(current, "fn", None)
        depth += 1


def _format_config(config: object) -> str:
    kwargs = getattr(config, "kwargs", None)
    num_warps = getattr(config, "num_warps", None)
    num_stages = getattr(config, "num_stages", None)
    if kwargs is not None:
        return (
            f"kwargs={dict(kwargs)}, num_warps={num_warps}, "
            f"num_stages={num_stages}"
        )
    return repr(config)


def _print_autotune_state() -> None:
    print("autotune wrapper chain:")
    found_cache = False
    for depth, node in _unwrap_kernel_chain(
        chunk_gated_delta_rule_fwd_kernel_h_blockdim64
    ):
        print(f"  depth={depth} type={type(node).__name__}")
        cache = getattr(node, "cache", None)
        if isinstance(cache, dict) and cache:
            found_cache = True
            print(f"  autotune cache entries={len(cache)}")
            for key, config in cache.items():
                print(f"    key={key!r}: {_format_config(config)}")
    if not found_cache:
        print("  autotune cache is not exposed by this Triton build")


def _percentile(sorted_values: list[float], fraction: float) -> float:
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = fraction * (len(sorted_values) - 1)
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    weight = position - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight


def main() -> None:
    args = _parse_args()
    if args.tokens < 64 or args.tokens % 64 != 0:
        raise ValueError("--tokens must be a positive multiple of 64")
    if args.warmup < 1 or args.repeats < 1:
        raise ValueError("--warmup and --repeats must be positive")
    if not torch.cuda.is_available() or torch.version.hip is None:
        raise RuntimeError("This internal replay requires an AMD/HIP device")

    device = torch.device("cuda")
    state_dtype = torch.bfloat16 if args.state_dtype == "bf16" else torch.float32
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    # Qwen3.5-27B TP=1 GDN shape observed in the online 4096-token path.
    batch, tokens, key_heads, value_heads = 1, args.tokens, 16, 48
    key_dim = value_dim = 128
    chunk_size = 64

    def make_case(case_tokens: int) -> tuple[torch.Tensor, ...]:
        generator = torch.Generator(device=device)
        case_seed = args.seed if case_tokens == tokens else args.seed + case_tokens
        generator.manual_seed(case_seed)
        k = torch.randn(
            batch,
            case_tokens,
            key_heads,
            key_dim,
            generator=generator,
            device=device,
            dtype=torch.bfloat16,
        ).mul_(0.02)
        w = torch.randn(
            batch,
            case_tokens,
            value_heads,
            key_dim,
            generator=generator,
            device=device,
            dtype=torch.bfloat16,
        ).mul_(0.02)
        u = torch.randn(
            batch,
            case_tokens,
            value_heads,
            value_dim,
            generator=generator,
            device=device,
            dtype=torch.bfloat16,
        ).mul_(0.02)

        # chunk_local_cumsum produces FP32, monotonically decreasing log
        # decay values that restart at every 64-token chunk.
        num_chunks = (case_tokens + chunk_size - 1) // chunk_size
        g_steps = -torch.rand(
            batch,
            num_chunks,
            chunk_size,
            value_heads,
            generator=generator,
            device=device,
            dtype=torch.float32,
        ).mul_(0.02)
        g = (
            g_steps.cumsum(dim=2)
            .reshape(batch, num_chunks * chunk_size, value_heads)[:, :case_tokens]
            .contiguous()
        )
        initial_state = torch.zeros(
            batch,
            value_heads,
            value_dim,
            key_dim,
            device=device,
            dtype=state_dtype,
        )
        cu_seqlens = torch.tensor(
            [0, case_tokens], device=device, dtype=torch.long
        )
        return k, w, u, g, initial_state, cu_seqlens

    def run_case(
        case: tuple[torch.Tensor, ...],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        k, w, u, g, initial_state, cu_seqlens = case
        return chunk_gated_delta_rule_fwd_h(
            k=k,
            w=w,
            u=u,
            g=g,
            initial_state=initial_state,
            output_final_state=True,
            chunk_size=chunk_size,
            save_new_value=True,
            cu_seqlens=cu_seqlens,
        )

    props = torch.cuda.get_device_properties(device)
    print("INTERNAL KERNEL REPLAY ONLY - not an official benchmark")
    print(
        f"device={props.name}, hip={torch.version.hip}, "
        f"arch={getattr(props, 'gcnArchName', 'unknown')}"
    )
    print(
        f"shape: T={tokens}, Hk={key_heads}, Hv={value_heads}, "
        f"K={key_dim}, V={value_dim}, BT={chunk_size}, "
        f"state_dtype={state_dtype}"
    )
    print(f"service_warmup={args.service_warmup}")

    if args.service_warmup:
        prime_start = time.perf_counter()
        with torch.inference_mode():
            for prime_tokens in (16, 32, 64):
                prime_result = run_case(make_case(prime_tokens))
        torch.cuda.synchronize(device)
        print(
            "service_warmup_tokens=(16,32,64), "
            f"elapsed_s={time.perf_counter() - prime_start:.3f}"
        )
        _print_autotune_state()
        del prime_result
        torch.cuda.empty_cache()

    case = make_case(tokens)

    torch.cuda.reset_peak_memory_stats(device)
    compile_start = time.perf_counter()
    with torch.inference_mode():
        result = run_case(case)
    torch.cuda.synchronize(device)
    compile_seconds = time.perf_counter() - compile_start
    print(f"first_call_with_compile_and_autotune_s={compile_seconds:.3f}")
    _print_autotune_state()

    with torch.inference_mode():
        for _ in range(args.warmup):
            result = run_case(case)
    torch.cuda.synchronize(device)

    events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
    with torch.inference_mode():
        for _ in range(args.repeats):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            result = run_case(case)
            end.record()
            events.append((start, end))
    torch.cuda.synchronize(device)

    timings = sorted(start.elapsed_time(end) for start, end in events)
    print(
        "event_ms: "
        f"mean={statistics.fmean(timings):.4f}, "
        f"median={statistics.median(timings):.4f}, "
        f"p95={_percentile(timings, 0.95):.4f}, "
        f"min={timings[0]:.4f}, max={timings[-1]:.4f}, "
        f"repeats={len(timings)}"
    )
    print(f"peak_allocated_mib={torch.cuda.max_memory_allocated(device) / 2**20:.1f}")

    h, v_new, final_state = result
    finite = all(bool(torch.isfinite(t).all().item()) for t in result)
    print(
        f"outputs: h={tuple(h.shape)}/{h.dtype}, "
        f"v_new={tuple(v_new.shape)}/{v_new.dtype}, "
        f"final_state={tuple(final_state.shape)}/{final_state.dtype}, "
        f"finite={finite}"
    )
    print(
        f"checksums: v_new_abs_mean={v_new.float().abs().mean().item():.8f}, "
        f"final_state_abs_mean={final_state.float().abs().mean().item():.8f}"
    )


if __name__ == "__main__":
    main()
