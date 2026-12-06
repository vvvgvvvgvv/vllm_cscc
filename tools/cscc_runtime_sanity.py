#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Print CSCC runtime state for stale wheel/process diagnosis.

This helper is intentionally outside the serving hot path. It imports the
installed vLLM package, reports where key modules are loaded from, and scans
that installed tree for failed experiment switches that should not survive a
rollback.
"""

from __future__ import annotations

import importlib
import os
from pathlib import Path


ACTIVE_ENV_PREFIX = "VLLM_CSCC_"

FAILED_PATTERNS = (
    "GFX936_WAVE4_GEMV",
    "M24_GATE_UP_GEMM",
    "PREFILL_SINGLE_NON_VARLEN",
    "CHUNK_DELTA_H_FASTPATH",
    "GDN_AMD_TUNE",
    "KV_ZERO_ALLOC",
    "FUSED_NORM_GATE",
    "FUSED_RMSNORM_GATE",
    "TTFT_TRACE",
    "PREFILL_PROFILE",
    "INTERNAL_PROFILE",
)

KEY_MODULES = (
    "vllm",
    "vllm.model_executor.layers.utils",
    "vllm.model_executor.models.qwen3_next",
    "vllm.model_executor.models.qwen3_5",
    "vllm.model_executor.layers.fla.ops.chunk_delta_h",
    "vllm.v1.attention.ops.triton_unified_attention",
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def source_fallback_path(module_name: str) -> Path | None:
    if module_name == "vllm":
        path = REPO_ROOT / "vllm" / "__init__.py"
    else:
        path = REPO_ROOT / Path(*module_name.split(".")).with_suffix(".py")
    return path.resolve() if path.exists() else None


def module_path(module_name: str) -> tuple[Path | None, str | None]:
    try:
        module = importlib.import_module(module_name)
    except Exception as exc:  # pragma: no cover - diagnostic fallback only.
        return source_fallback_path(module_name), f"import failed: {exc}"
    filename = getattr(module, "__file__", None)
    return (Path(filename).resolve() if filename else None), None


def print_module_paths() -> Path | None:
    print("== module paths ==")
    vllm_root = None
    for name in KEY_MODULES:
        path, error = module_path(name)
        suffix = f" ({error})" if error else ""
        print(f"{name}: {path}{suffix}")
        if name == "vllm" and path is not None:
            vllm_root = path.parent
    return vllm_root


def print_cscc_env() -> None:
    print("\n== CSCC env ==")
    matched = False
    for key, value in sorted(os.environ.items()):
        if key.startswith(ACTIVE_ENV_PREFIX):
            matched = True
            print(f"{key}={value}")
    if not matched:
        print("(none)")


def scan_failed_patterns(root: Path | None) -> None:
    print("\n== failed candidate scan ==")
    if root is None or not root.exists():
        print("cannot locate installed vllm package root")
        return

    hits: list[str] = []
    for path in root.rglob("*.py"):
        parts = set(path.parts)
        if "__pycache__" in parts:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError as exc:
            hits.append(f"{path}: read failed: {exc}")
            continue
        for pattern in FAILED_PATTERNS:
            if pattern in text:
                rel = path.relative_to(root)
                hits.append(f"{rel}: contains {pattern}")

    if hits:
        for hit in hits:
            print(hit)
    else:
        print("no failed candidate strings found")


def scan_active_switches(root: Path | None) -> None:
    print("\n== active CSCC switches in installed source ==")
    if root is None or not root.exists():
        print("cannot locate installed vllm package root")
        return

    hits: list[str] = []
    for path in root.rglob("*.py"):
        parts = set(path.parts)
        if "__pycache__" in parts:
            continue
        try:
            for lineno, line in enumerate(
                path.read_text(encoding="utf-8", errors="ignore").splitlines(),
                start=1,
            ):
                if ACTIVE_ENV_PREFIX in line:
                    rel = path.relative_to(root)
                    hits.append(f"{rel}:{lineno}: {line.strip()}")
        except OSError as exc:
            hits.append(f"{path}: read failed: {exc}")

    if hits:
        for hit in hits:
            print(hit)
    else:
        print("no CSCC switches found")


def main() -> None:
    root = print_module_paths()
    print_cscc_env()
    scan_failed_patterns(root)
    scan_active_switches(root)


if __name__ == "__main__":
    main()
