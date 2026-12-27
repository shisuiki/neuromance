# SPDX-License-Identifier: Apache-2.0
"""Volta sm_70 CUDA extension loader & wrapper for Inkling2 relative-bias decode/verify attention.

Provides a drop-in replacement for `rel_decode_attention` in `attention_sm70.py` backed by
`csrc/attn_rel_dec.cu` (zero-spill HMMA.884, FP8 E4M3FN & FP16 paged KV, fused `gate_sink`,
CUDA-graph-safe persistent split-KV workspace).
"""

from __future__ import annotations

import logging
from typing import Any

import torch

from ._cuda_loader import get_empty_f32 as _get_empty_f32
from ._cuda_loader import load_ext, preallocate_split_kv_workspace

log = logging.getLogger(__name__)

_EXT: Any = None
_WORKSPACES: dict[tuple[str, int | None], tuple[torch.Tensor, torch.Tensor]] = {}
_DEFAULT_SLOTS = 32768  # 32768 * (128 + 2) * 4 B ~= 16.25 MB per device


def load_attn_rel_dec_ext(verbose: bool = False) -> Any:
    """Build (if needed) and import `inkling_attn_rel_dec` from `csrc/attn_rel_dec.cu`."""
    global _EXT
    if _EXT is None:
        _EXT = load_ext("inkling_attn_rel_dec", "attn_rel_dec.cu", "attn_rel_dec", verbose=verbose)
    return _EXT


def preallocate_workspace(
    slots: int = _DEFAULT_SLOTS,
    device: torch.device | str | int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pre-allocate persistent split-KV workspace `(o_part, ml_part)` outside CUDA graph capture."""
    return preallocate_split_kv_workspace(
        _WORKSPACES,
        slots=slots,
        head_dim=128,
        default_slots=_DEFAULT_SLOTS,
        tag="attn_rel_dec_cuda",
        device=device,
    )


def plan_rel_decode_splits(
    is_local: bool,
    num_reqs: int,
    max_query_len: int,
    num_heads: int,
    num_kv_heads: int,
    rel_extent: int = 1024,
    num_sms: int = 80,
) -> int:
    """Choose wave-aligned split-KV count for Volta sm_70 `attn_rel_dec.cu` (80 SMs)."""
    work = max(1, num_reqs * num_kv_heads)
    group = max(1, num_heads // max(1, num_kv_heads))
    max_nr = max(1, max_query_len * group)
    if is_local:
        # SWA-1024 = 32 tiles of 32 tokens. Keep CTAs wave-aligned on 80 SMs (avoid tail waves).
        max_tiles = max(1, (rel_extent + 31) // 32)
        if work <= 4:
            target = 16 if max_nr > 8 else 8
            return min(target, max(1, max_tiles // 2))
        if work <= 16:
            return min(8, max(1, max_tiles // 4))
        if work <= 64:
            return min(2, max(1, max_tiles // 8))
        return 1
    # Global attention: keep S <= 32 (fast single-pass warp-register combine) and align to 80 SMs
    # (128-160 CTAs = 1.6-2 CTAs/SM, avoiding 240+ tail-wave quantization).
    if work <= 2:
        return 32
    if work <= 4:
        return 20
    if work <= 16:
        return 10
    if work <= 32:
        return 5
    if work <= 64:
        return 2
    return 1


def rel_decode_attention_cuda(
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
    is_local: bool,
    num_splits: int,
    window: int | None = None,
    t_warps_override: int = 0,
) -> None:
    """Volta sm_70 CUDA relative-bias GQA decode & verify attention with fused `gate_sink`."""
    num_tokens, num_heads, head_dim = q.shape
    if num_tokens == 0:
        return
    assert head_dim == 128, f"attn_rel_dec_cuda requires head_dim=128, got {head_dim}"

    extent = rel_logits.shape[2] - 256
    eff_window = (extent if is_local else 0) if window is None else window

    is_fp8_kv = key_cache.element_size() == 1
    kc_arg = key_cache.view(torch.uint8) if is_fp8_kv else key_cache
    vc_arg = value_cache.view(torch.uint8) if is_fp8_kv else value_cache

    if num_splits <= 0:
        num_splits = plan_rel_decode_splits(
            is_local=is_local,
            num_reqs=int(cache_seqlens.shape[0]),
            max_query_len=max_query_len,
            num_heads=num_heads,
            num_kv_heads=int(key_cache.shape[2]),
            rel_extent=extent,
        )

    ext = load_attn_rel_dec_ext()
    if num_splits > 1:
        slots = num_tokens * num_heads * num_splits
        o_part, ml_part = preallocate_workspace(slots=slots, device=q.device)
    else:
        empty = _get_empty_f32(q.device)
        o_part, ml_part = empty, empty

    ext.attn_rel_dec_forward(
        q,
        kc_arg,
        vc_arg,
        rel_logits,
        gate,
        sinks,
        out,
        block_table,
        cache_seqlens,
        cu_seqlens_q,
        o_part,
        ml_part,
        int(max_query_len),
        int(num_actual_tokens),
        float(softmax_scale),
        int(eff_window),
        int(num_splits),
        int(t_warps_override),
    )
