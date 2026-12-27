# SPDX-License-Identifier: Apache-2.0
"""Shared Volta (sm_70) CUDA extension loader and device workspace helpers for `inkling_v100.ops`."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

_EMPTY_F32_BY_DEV: dict[tuple[str, int | None], torch.Tensor] = {}
_LINEAR_SLOTS_BY_DEV: dict[tuple[str, int | None], torch.Tensor] = {}


def pkg_dir() -> Path:
    return Path(__file__).resolve().parents[1]


def ext_dir(subdir: str | None = None) -> Path:
    env_dir = os.environ.get("INKLING_V100_EXT_DIR")
    base = Path(env_dir) if env_dir else (pkg_dir() / "_ext")
    p = (base / subdir) if subdir else base
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_ext(
    name: str,
    csrc_name: str,
    build_subdir: str | None = None,
    *,
    fast_math: bool = False,
    ptxas_v: bool = True,
    watch_headers: Sequence[str] = (),
    extra_cflags: Sequence[str] | None = ("-O3", "-std=c++17"),
    force_rebuild: bool = False,
    verbose: bool = False,
) -> Any:
    """Compile (once) and import `inkling_v100/csrc/<csrc_name>` via `sm70_build`."""
    from ..sm70_build import load_sm70_cuda_ext

    csrc_dir = pkg_dir() / "csrc"
    cuda_flags = ["-O3", "-gencode=arch=compute_70,code=sm_70", "-std=c++17"]
    if fast_math:
        cuda_flags.append("--use_fast_math")
    if ptxas_v:
        cuda_flags.append("--ptxas-options=-v")
    headers = [csrc_dir / h for h in watch_headers]
    return load_sm70_cuda_ext(
        name=name,
        sources=[csrc_dir / csrc_name],
        build_dir=ext_dir(build_subdir),
        extra_cuda_cflags=cuda_flags,
        extra_cflags=list(extra_cflags) if extra_cflags is not None else None,
        watch_headers=headers,
        force_rebuild=force_rebuild,
        verbose=verbose,
    )


def normalize_device(device: torch.device | str | int | None = None) -> torch.device:
    dev = torch.device("cuda") if device is None else torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    return dev


def get_empty_f32(device: torch.device) -> torch.Tensor:
    key = (device.type, device.index)
    t = _EMPTY_F32_BY_DEV.get(key)
    if t is None:
        t = torch.empty((0,), dtype=torch.float32, device=device)
        if not torch.cuda.is_current_stream_capturing():
            _EMPTY_F32_BY_DEV[key] = t
    return t


def get_linear_slots(
    num_tokens: int,
    device: torch.device,
    *,
    tag: str = "linear_slots",
    min_cap: int = 8192,
) -> torch.Tensor:
    key = (device.type, device.index)
    ls = _LINEAR_SLOTS_BY_DEV.get(key)
    if ls is None or ls.numel() < num_tokens:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(f"{tag} buffer too small for {num_tokens} tokens in capture")
        new_ls = torch.arange(max(num_tokens, min_cap), dtype=torch.int64, device=device)
        if ls is None:
            _LINEAR_SLOTS_BY_DEV[key] = new_ls
        return new_ls[:num_tokens]
    return ls[:num_tokens]


def preallocate_split_kv_workspace(
    cache: dict[tuple[str, int | None], tuple[torch.Tensor, torch.Tensor]],
    *,
    slots: int,
    head_dim: int,
    default_slots: int,
    tag: str,
    device: torch.device | str | int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pre-allocate persistent split-KV `(o_part, ml_part)` buffers outside CUDA graph capture."""
    dev = normalize_device(device)
    key = (dev.type, dev.index)
    cur = cache.get(key)
    need_o = slots * head_dim
    need_ml = slots * 2
    if cur is not None and cur[0].numel() >= need_o and cur[1].numel() >= need_ml:
        return cur
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            f"{tag}: split-KV workspace ({slots} slots x {head_dim}) cannot be allocated inside "
            f"CUDA graph capture; preallocate before capture."
        )
    alloc_slots = max(slots, default_slots)
    o_part = torch.empty((alloc_slots * head_dim,), dtype=torch.float32, device=dev)
    ml_part = torch.empty((alloc_slots * 2,), dtype=torch.float32, device=dev)
    if cur is None:
        cache[key] = (o_part, ml_part)
    return o_part, ml_part
