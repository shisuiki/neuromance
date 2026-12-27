# SPDX-License-Identifier: Apache-2.0
"""Volta sm_70 CUDA extension loader & runtime helpers for Inkling2 Global-KV TurboQuant K6V4 (+ ExactVPool)."""

from __future__ import annotations

import hashlib
import os
from typing import Any

import torch

from ._attn_kv_quant_base import (
    ETILE,
    ExactPoolTuple,
    ensure_exact_pool as _ensure_exact_pool,
    env_aligned_tile,
    env_flag_on,
    plan_and_alloc_decode_ws,
    register_exact_owner,
    unpack_exact_pool_read,
    unpack_exact_pool_write,
)
from ._cuda_loader import get_linear_slots, load_ext

_EXT: Any = None
_ACTIVE_OWNERS: list[Any] = []
_PREALLOC_INSTALLED = False
HALF_B = 84


def k6v4_global_enabled() -> bool:
    return env_flag_on("INKLING_K6V4", "0")


def k6v4_sinks_cfg() -> int:
    return env_aligned_tile("INKLING_K6V4_SINKS", "64", ETILE)


def k6v4_recent_cfg() -> int:
    return env_aligned_tile("INKLING_K6V4_RECENT", "256", ETILE)


def _pool_slots_override() -> int:
    return int(os.environ.get("INKLING_K6V4_POOL_SLOTS", "0") or "0")


def layer_seeds(prefix: str, pass_idx: int, tp_rank: int) -> tuple[int, int]:
    hk = hashlib.sha256(f"ink.k6v4.K.{prefix}.p{pass_idx}.r{tp_rank}".encode()).digest()
    hv = hashlib.sha256(f"ink.k6v4.V.{prefix}.p{pass_idx}.r{tp_rank}".encode()).digest()
    return int.from_bytes(hk[:4], "little"), int.from_bytes(hv[:4], "little")


def load_attn_rel_k6v4_ext(verbose: bool = False) -> Any:
    """Build (if needed) and import `inkling_attn_rel_k6v4` from `csrc/attn_rel_k6v4.cu`."""
    global _EXT
    if _EXT is None:
        _EXT = load_ext("inkling_attn_rel_k6v4", "attn_rel_k6v4.cu", "attn_rel_k6v4", verbose=verbose)
    return _EXT


def get_k6v4_linear_slots(num_tokens: int, device: torch.device) -> torch.Tensor:
    return get_linear_slots(num_tokens, device, tag="K6V4 linear_slots")


def ensure_exact_pool(
    owner_mod: Any,
    pass_idx: int,
    key_cache: torch.Tensor,
    max_num_seqs: int = 64,
) -> ExactPoolTuple | None:
    """Return per-(layer, pass) ExactVPool buffers, allocating lazily before CUDA graph capture."""
    return _ensure_exact_pool(
        owner_mod,
        pass_idx,
        key_cache,
        attr_prefix="_k6v4_",
        mode_tag="attn_rel_k6v4_cuda",
        pool_slots_override=_pool_slots_override(),
        max_num_seqs=max_num_seqs,
    )


def get_pass_seeds(owner_mod: Any, pass_idx: int) -> tuple[int, int]:
    eff_pass = 0 if (owner_mod.elr_global_kv or not owner_mod.pass_caches) else pass_idx
    seeds = owner_mod._k6v4_seeds.get(eff_pass)
    if seeds is None:
        seeds = layer_seeds(owner_mod.prefix, eff_pass, owner_mod.tp_rank)
        owner_mod._k6v4_seeds[eff_pass] = seeds
    return seeds


def register_k6v4_owner(owner_mod: Any) -> None:
    global _PREALLOC_INSTALLED
    if _PREALLOC_INSTALLED:
        if owner_mod not in _ACTIVE_OWNERS:
            _ACTIVE_OWNERS.append(owner_mod)
        return
    _PREALLOC_INSTALLED = register_exact_owner(
        owner_mod,
        active_owners=_ACTIVE_OWNERS,
        patch_flag="_inkling_k6v4_prealloc",
        slots_tag="K6V4 linear_slots",
        ensure_pool_fn=ensure_exact_pool,
        on_pass_fn=get_pass_seeds,
    )


def k6v4_scatter_write_cuda(
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    kv_slot_mapping: torch.Tensor,
    *,
    seed_k: int,
    seed_v: int,
    positions: torch.Tensor | None = None,
    token_seq_lens: torch.Tensor | None = None,
    pool: ExactPoolTuple | None = None,
    sinks: int = 0,
    recent: int = 0,
) -> None:
    em, eo, es, ev, ec, n_sink, n_rec = unpack_exact_pool_write(pool)
    load_attn_rel_k6v4_ext().k6v4_scatter_write(
        k_in, v_in, key_cache.view(torch.uint8), value_cache.view(torch.uint8),
        kv_slot_mapping, positions, token_seq_lens,
        em, eo, es, ev, ec, int(sinks), int(recent), int(n_sink), int(n_rec),
        int(seed_k), int(seed_v),
    )


def rel_k6v4_decode_attention_cuda(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    rel_logits: torch.Tensor,
    gate: torch.Tensor,
    sinks: torch.Tensor,
    out: torch.Tensor,
    *,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_query_len: int,
    num_actual_tokens: int,
    softmax_scale: float,
    seed_k: int,
    seed_v: int,
    num_splits: int = 0,
    pool: ExactPoolTuple | None = None,
) -> None:
    if q.shape[0] == 0:
        return
    num_splits, o_part, ml_part = plan_and_alloc_decode_ws(q, cache_seqlens, max_query_len, num_splits)
    em, es, ev = unpack_exact_pool_read(pool)
    load_attn_rel_k6v4_ext().attn_rel_k6v4_dec_forward(
        q, key_cache.view(torch.uint8), value_cache.view(torch.uint8),
        rel_logits, gate, sinks, out, block_table, cache_seqlens, cu_seqlens_q,
        o_part, ml_part, int(max_query_len), int(num_actual_tokens), float(softmax_scale),
        int(num_splits), int(seed_k), int(seed_v), em, es, ev,
    )


def rel_k6v4_prefill_wmma_cuda(
    q: torch.Tensor,
    r: torch.Tensor,
    rel_proj: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    gate: torch.Tensor,
    sinks: torch.Tensor,
    out: torch.Tensor,
    *,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_query_len: int,
    num_actual_tokens: int,
    softmax_scale: float,
    seed_k: int,
    seed_v: int,
    pool: ExactPoolTuple | None = None,
) -> None:
    if q.shape[0] == 0:
        return
    em, es, ev = unpack_exact_pool_read(pool)
    load_attn_rel_k6v4_ext().attn_rel_k6v4_pf_wmma_forward(
        q, r, rel_proj, key_cache.view(torch.uint8), value_cache.view(torch.uint8),
        gate, sinks, out, block_table, cache_seqlens, cu_seqlens_q,
        int(max_query_len), int(num_actual_tokens), float(softmax_scale),
        int(seed_k), int(seed_v), em, es, ev,
    )


def dfly2_k6v4_ctx_attn_cuda(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    rel_all: torch.Tensor,
    out: torch.Tensor,
    lse_out: torch.Tensor | None,
    block_table: torch.Tensor,
    ctx_lens: torch.Tensor,
    anchor_pos: torch.Tensor,
    o_part: torch.Tensor,
    ml_part: torch.Tensor,
    *,
    Q: int,
    slot_fixed: int,
    softmax_scale: float,
    num_splits: int,
    seed_k: int,
    seed_v: int,
    pool: ExactPoolTuple | None = None,
) -> None:
    em, es, ev = unpack_exact_pool_read(pool)
    load_attn_rel_k6v4_ext().dfly2_k6v4_ctx_attn_forward(
        q, key_cache.view(torch.uint8), value_cache.view(torch.uint8),
        rel_all, out, lse_out, block_table, ctx_lens, anchor_pos, o_part, ml_part,
        int(Q), int(slot_fixed), float(softmax_scale), int(num_splits),
        int(seed_k), int(seed_v), em, es, ev,
    )
