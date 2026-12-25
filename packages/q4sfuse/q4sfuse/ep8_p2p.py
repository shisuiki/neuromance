# SPDX-License-Identifier: Apache-2.0
"""Volta (sm_70) 8-GPU (DP2 x TP4-Attn + EP8-MoE) GPUDirect PCIe P2P + NVLink2 Collective Wrapper.

Wraps `csrc/q4s_ep8_p2p.cu` with process-safe AOT/JIT compilation (`sm70_build.load_sm70_cuda_ext`)
and clean lifecycle helpers for both:
  1. Single-process 8-GPU multi-threaded harnesses (`init_single_process_8gpu()`), and
  2. Multi-process 8-worker vLLM / `torch.distributed` setups (`init_multiprocess_ep8(ep_group)`).
"""

from __future__ import annotations

import os
from pathlib import Path
from types import ModuleType
from typing import Any

import torch

_EXT_NAME = "q4s_ep8_p2p"
_EXT_CACHE: ModuleType | None = None
_ALLOCATED_SLABS: list[tuple[int, int]] = []


def _pkg_dir() -> Path:
    return Path(__file__).resolve().parent


def _default_ext_dir() -> Path:
    env = os.environ.get("Q4S_EXT_DIR")
    return Path(env) if env else (_pkg_dir() / "_ext")


def load_ep8_p2p_ext(verbose: bool = False, force_rebuild: bool = False) -> ModuleType:
    global _EXT_CACHE
    if _EXT_CACHE is not None and not force_rebuild:
        return _EXT_CACHE
    csrc = _pkg_dir() / "csrc" / "q4s_ep8_p2p.cu"
    if not csrc.exists():
        raise FileNotFoundError(f"q4sfuse.ep8_p2p: CUDA source not found: {csrc}")
    ext_dir = _default_ext_dir()
    ext_dir.mkdir(parents=True, exist_ok=True)
    rebuild = force_rebuild or os.environ.get("Q4S_REBUILD_EXT") == "1"
    from .sm70_build import load_sm70_cuda_ext

    mod = load_sm70_cuda_ext(
        name=_EXT_NAME,
        sources=[csrc],
        build_dir=ext_dir / f"_build_{_EXT_NAME}",
        extra_cuda_cflags=[
            "-O3",
            "-gencode=arch=compute_70,code=sm_70",
            "-std=c++17",
            "--ptxas-options=-v",
        ],
        extra_cflags=["-O3", "-std=c++17"],
        force_rebuild=rebuild,
        verbose=verbose,
    )
    _EXT_CACHE = mod
    return mod


def init_single_process_8gpu(verbose: bool = False) -> ModuleType:
    """Enable all 56 P2P links, allocate 8 slabs, and initialize all 8 ranks in one process."""
    ext = load_ep8_p2p_ext(verbose=verbose)
    ext.enable_all_peer_access(8)
    ptrs = [ext.alloc_slab(d) for d in range(8)]
    _ALLOCATED_SLABS.extend((d, ptrs[d]) for d in range(8))
    for r in range(8):
        ext.init_rank(r, r, ptrs)
    return ext


def init_multiprocess_ep8(ep_group: Any, rank: int, dev: int, verbose: bool = False) -> ModuleType:
    """Exchange single-slab CUDA IPC handles across an 8-rank `torch.distributed` process group."""
    import torch.distributed as dist

    ext = load_ep8_p2p_ext(verbose=verbose)
    my_ptr = ext.alloc_slab(dev)
    _ALLOCATED_SLABS.append((dev, my_ptr))
    my_handle = ext.ipc_handle(dev, my_ptr)
    all_handles: list[bytes | None] = [None] * 8
    dist.all_gather_object(all_handles, my_handle, group=ep_group)
    ptrs: list[int] = []
    for r in range(8):
        if r == rank:
            ptrs.append(my_ptr)
        else:
            h = all_handles[r]
            assert h is not None
            ptrs.append(ext.ipc_open(dev, h))
    ext.init_rank(rank, dev, ptrs)
    dist.barrier(group=ep_group)
    return ext


def cleanup_slabs() -> None:
    if _EXT_CACHE is None:
        return
    while _ALLOCATED_SLABS:
        dev, ptr = _ALLOCATED_SLABS.pop()
        try:
            _EXT_CACHE.free_slab(dev, ptr)
        except Exception:
            pass
