# SPDX-License-Identifier: Apache-2.0
"""Shared ExactVPool, owner registration, and workspace helpers for Inkling2 Global-KV K6V4 & K8V4."""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

import torch

from ._cuda_loader import get_empty_f32, get_linear_slots
from .attn_rel_dec_cuda import plan_rel_decode_splits, preallocate_workspace as preallocate_dec_ws

ETILE = 16

ExactPoolTuple = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int]


def env_flag_on(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes", "on")


def env_aligned_tile(name: str, default: str, tile: int = ETILE) -> int:
    v = int(os.environ.get(name, default) or "0")
    return ((v + tile - 1) & ~(tile - 1)) if v > 0 else 0


def _compute_exact_pool_slots(
    s_tiles: int, r_tiles: int, ovr: int, max_num_seqs: int
) -> tuple[int, int]:
    if ovr > 0:
        if s_tiles > 0 and r_tiles > 0:
            n_sink = max(s_tiles * 4, int(ovr * s_tiles / (s_tiles + r_tiles)))
            return n_sink, max(r_tiles * 4, ovr - n_sink)
        return (ovr, 0) if s_tiles > 0 else (0, ovr)
    n_sink = min(256, max(32, max_num_seqs) * s_tiles) if s_tiles > 0 else 0
    n_rec = min(768, max(32, max_num_seqs) * r_tiles) if r_tiles > 0 else 0
    return n_sink, n_rec


def ensure_exact_pool(
    owner_mod: Any,
    pass_idx: int,
    key_cache: torch.Tensor,
    *,
    attr_prefix: str,
    mode_tag: str,
    pool_slots_override: int,
    max_num_seqs: int = 64,
) -> ExactPoolTuple | None:
    """Return per-(layer, pass) ExactVPool buffers, allocating lazily before CUDA graph capture."""
    sinks = int(getattr(owner_mod, f"{attr_prefix}sinks"))
    recent = int(getattr(owner_mod, f"{attr_prefix}recent"))
    if sinks <= 0 and recent <= 0:
        return None
    eff_pass = 0 if (owner_mod.elr_global_kv or not owner_mod.pass_caches) else pass_idx
    pools = getattr(owner_mod, f"{attr_prefix}pools")
    num_blocks = int(key_cache.shape[0])
    page = int(key_cache.shape[1])
    total_sub = num_blocks * (page // ETILE)
    cur = pools.get(eff_pass)
    if cur is not None and cur[0].numel() == total_sub:
        return cur
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(f"{mode_tag}: ExactVPool cannot be allocated inside CUDA graph capture")
    dev = key_cache.device
    s_tiles = sinks // ETILE
    r_tiles = (recent // ETILE + 2) if recent > 0 else 0
    n_sink, n_rec = _compute_exact_pool_slots(s_tiles, r_tiles, pool_slots_override, max_num_seqs)
    n_tot = n_sink + n_rec
    res: ExactPoolTuple = (
        torch.full((total_sub,), -1, dtype=torch.int32, device=dev),
        torch.full((n_tot,), -1, dtype=torch.int32, device=dev),
        torch.zeros((n_tot,), dtype=torch.int64, device=dev),
        torch.empty((n_tot, ETILE, 2, 128), dtype=torch.uint8, device=dev),
        torch.zeros((2,), dtype=torch.int32, device=dev),
        n_sink,
        n_rec,
    )
    pools[eff_pass] = res
    return res


def register_exact_owner(
    owner_mod: Any,
    *,
    active_owners: list[Any],
    patch_flag: str,
    slots_tag: str,
    ensure_pool_fn: Callable[[Any, int, torch.Tensor, int], Any],
    on_pass_fn: Callable[[Any, int], None] | None = None,
) -> bool:
    """Register `owner_mod` and install pre-capture CudaGraphManager workspace/pool preallocation."""
    if owner_mod not in active_owners:
        active_owners.append(owner_mod)
    try:
        from vllm.v1.worker.gpu import cudagraph_utils as CU

        M = CU.CudaGraphManager
        if not getattr(M, patch_flag, False):
            prev = M.capture

            def capture(self, *a, **kw):
                try:
                    dev = torch.device(self.device) if not isinstance(self.device, torch.device) else self.device
                    if dev.type == "cuda":
                        get_linear_slots(8192, dev, tag=slots_tag)
                        preallocate_dec_ws(slots=65536, device=dev)
                        cfg = getattr(self, "vllm_config", None)
                        mseqs = int(cfg.scheduler_config.max_num_seqs) if cfg is not None else 64
                        for owner in active_owners:
                            n_p = 1 if (owner.elr_global_kv or not owner.pass_caches) else len(owner.conv_states)
                            for p in range(n_p):
                                if on_pass_fn is not None:
                                    on_pass_fn(owner, p)
                                _, kvc = owner._pass_cache(p)
                                if isinstance(kvc, torch.Tensor) and kvc.numel() > 0:
                                    kc, _ = owner._split_kv_cache(kvc)
                                    ensure_pool_fn(owner, p, kc, mseqs)
                except Exception:
                    pass
                return prev(self, *a, **kw)

            M.capture = capture
            setattr(M, patch_flag, True)
        return True
    except Exception:
        return False


def unpack_exact_pool_write(
    pool: ExactPoolTuple | None,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, int, int]:
    if pool is None:
        return None, None, None, None, None, 0, 0
    return pool


def unpack_exact_pool_read(
    pool: ExactPoolTuple | None,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    if pool is None:
        return None, None, None
    em, _, es, ev, _, _, _ = pool
    return em, es, ev


def plan_and_alloc_decode_ws(
    q: torch.Tensor,
    cache_seqlens: torch.Tensor,
    max_query_len: int,
    num_splits: int,
) -> tuple[int, torch.Tensor, torch.Tensor]:
    if num_splits <= 0:
        num_splits = plan_rel_decode_splits(
            False,
            num_reqs=int(cache_seqlens.shape[0]),
            max_query_len=max_query_len,
            num_heads=6,
            num_kv_heads=2,
            rel_extent=1024,
        )
    if num_splits > 1:
        o_part, ml_part = preallocate_dec_ws(slots=q.shape[0] * 6 * num_splits, device=q.device)
    else:
        empty = get_empty_f32(q.device)
        o_part, ml_part = empty, empty
    return num_splits, o_part, ml_part
