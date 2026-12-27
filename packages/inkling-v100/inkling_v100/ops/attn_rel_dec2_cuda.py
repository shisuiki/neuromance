# SPDX-License-Identifier: Apache-2.0
"""Volta sm_70 short-SASS 1-launch fused `kv_conv_prologue + decode_attention` (v2).

Replaces `attention_prologue` + `rel_decode_attention` with a single CUDA launch
backed by `csrc/attn_rel_dec2.cu` supporting BOTH FP16 and OCP FP8 E4M3FN separate
paged KV caches as well as `RingConv` (`N=16, cmax=1`) and paged conv caches (`N=4`).
"""

from __future__ import annotations

import logging
import os
from typing import Any

import torch

from ._cuda_loader import load_ext, normalize_device as _normalize_device

log = logging.getLogger(__name__)

MAX_CTAS = 80       # V100 SMs (1 CTA/SM resident for grid barrier; 2 CTAs/SM = 160 when smem <= 47 KB)
MAX_SPLITS = 40     # Default max splits per (request, KV head) (up to 80 in 2-CTA global mode)
MAX_QUERY_LEN = 8
_DEFAULT_SLOTS = 8192    # 8192 * (128 + 2) * 4 B ~= 4.06 MiB per device (C<=8 max is <=3840 slots)
_MAX_COUNTERS = 256      # >= 2 * MAX_CTAS (160) so req * H_kv + kvh never overflows in 2-CTA mode

_TWO_CTA = os.environ.get("INKLING_ATTN_DEC2_2CTA", "1").strip().lower() not in ("0", "false", "no", "off")
_NW = int(os.environ.get("INKLING_ATTN_DEC2_WARPS", "16"))
_PREFETCH = int(os.environ.get("INKLING_ATTN_DEC2_PREFETCH", "1").strip().lower() not in ("0", "false", "no", "off"))
_STOP = int(os.environ.get("INKLING_ATTN_DEC2_STOP", "0"))
assert _NW in (8, 16), f"INKLING_ATTN_DEC2_WARPS must be 8 or 16, got {_NW}"

_EXT: Any = None
_WORKSPACES: dict[tuple[str, int | None], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def dec2_enabled() -> bool:
    """True unless `INKLING_USE_CUDA_ATTN_DEC2=0` (defaults to enabled)."""
    return os.environ.get("INKLING_USE_CUDA_ATTN_DEC2", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def load_attn_rel_dec2_ext(verbose: bool = False) -> Any:
    """Build (if needed) and import `inkling_attn_rel_dec2` from `csrc/attn_rel_dec2.cu`."""
    global _EXT
    if _EXT is not None:
        return _EXT
    _EXT = load_ext(
        "inkling_attn_rel_dec2",
        "attn_rel_dec2.cu",
        "attn_rel_dec2",
        verbose=verbose,
    )
    return _EXT


def preallocate_dec2_workspace(
    device: torch.device | str | int | None = None,
    max_slots: int = _DEFAULT_SLOTS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pre-allocate persistent `(o_part, ml_part, counters, fault)` workspace outside CUDA graph capture.

    Also configures 96 KB dynamic shared memory attributes for all kernel instantiations on `device`
    when called outside capture, guaranteeing zero allocations or driver attribute updates during
    CUDA graph capture or replay.
    """
    dev = _normalize_device(device)
    key = (dev.type, dev.index)
    cur = _WORKSPACES.get(key)
    needed_o = max_slots * 128
    needed_ml = max_slots * 2
    if cur is not None and cur[0].numel() >= needed_o and cur[1].numel() >= needed_ml:
        return cur
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            f"attn_rel_dec2_cuda: workspace ({max_slots} slots) cannot be allocated inside "
            f"CUDA graph capture; call preallocate_dec2_workspace(device, max_slots>={max_slots}) before capture."
        )
    alloc_slots = max(max_slots, _DEFAULT_SLOTS)
    o_part = torch.empty((alloc_slots * 128,), dtype=torch.float32, device=dev)
    ml_part = torch.empty((alloc_slots * 2,), dtype=torch.float32, device=dev)
    if cur is not None:
        counters, fault = cur[2], cur[3]
    else:
        counters = torch.zeros((_MAX_COUNTERS,), dtype=torch.int32, device=dev)
        fault = torch.zeros((1,), dtype=torch.int32, device=dev)
    ws = (o_part, ml_part, counters, fault)
    _WORKSPACES[key] = ws
    # Configure smem attributes eagerly outside graph capture if the extension is loadable.
    ext = load_attn_rel_dec2_ext()
    with torch.cuda.device(dev):
        ext.configure_dec2_smem()
    return ws


def supports_dec2(
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    d_rel: int,
    dtype: torch.dtype,
) -> bool:
    """Static model-shape capability check for `attn_rel_dec2`."""
    return (
        dec2_enabled()
        and num_kv_heads > 0
        and num_heads == 3 * num_kv_heads
        and head_dim == 128
        and d_rel == 16
        and dtype == torch.float16
        and num_kv_heads <= MAX_CTAS
    )


def plan_dec2_splits(
    num_reqs: int,
    num_kv_heads: int,
    max_query_len: int = 1,
    is_local: bool = True,
) -> int:
    """CTAs per `(request, KV head)`; returns 0 if the batch does not fit the barrier residency budget.

    Depends only on batch dimensions (CUDA-graph safe).
    """
    if (
        not dec2_enabled()
        or num_reqs <= 0
        or num_kv_heads <= 0
        or max_query_len < 1
        or max_query_len > MAX_QUERY_LEN
    ):
        return 0
    work = num_reqs * num_kv_heads
    if _TWO_CTA and max_query_len <= (2 if _NW == 16 else 3):
        return min(40 if is_local else 80, (2 * MAX_CTAS) // work)
    return min(MAX_SPLITS, MAX_CTAS // work)


def _aligned(t: torch.Tensor, n: int) -> bool:
    return (t.data_ptr() % n) == 0


def _is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _is_supported_kv_dtype(dtype: torch.dtype) -> bool:
    if dtype in (torch.float16, torch.uint8):
        return True
    fp8_dtype = getattr(torch, "float8_e4m3fn", None)
    return fp8_dtype is not None and dtype == fp8_dtype


def _check_tensor(
    t: torch.Tensor,
    dtype: torch.dtype,
    ndim: int,
    *,
    shape: tuple[int, ...] | None = None,
    tail: tuple[int, ...] | None = None,
    stride_last: int | None = None,
    stride1: int | None = None,
    stride0_mod: int | None = None,
    align: int | None = None,
    contiguous: bool = False,
) -> bool:
    if t.dtype != dtype or t.dim() != ndim:
        return False
    if shape is not None and tuple(t.shape) != shape:
        return False
    if tail is not None and tuple(t.shape[-len(tail) :]) != tail:
        return False
    if contiguous and not t.is_contiguous():
        return False
    if stride_last is not None and t.stride(-1) != stride_last:
        return False
    if stride1 is not None and t.stride(1) != stride1:
        return False
    if stride0_mod is not None and (t.stride(0) % stride0_mod) != 0:
        return False
    return align is None or _aligned(t, align)


def _check_dec2_caches(
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    conv_cache: torch.Tensor,
) -> int:
    """Validate KV and conv caches; return `h_kv` (>0) on success or 0 on failure."""
    if (
        key_cache.dim() != 4
        or value_cache.dim() != 4
        or key_cache.shape != value_cache.shape
        or key_cache.dtype != value_cache.dtype
        or not _is_supported_kv_dtype(key_cache.dtype)
        or conv_cache.dim() != 4
    ):
        return 0
    _, page, h_kv, head_dim = key_cache.shape
    if head_dim != 128 or h_kv <= 0 or not _is_pow2(page):
        return 0
    if conv_cache.shape[1] != h_kv or not _is_pow2(conv_cache.shape[2]) or conv_cache.shape[3] < 256:
        return 0
    kv_es = key_cache.element_size()
    for cache in (key_cache, value_cache):
        if cache.stride(3) != 1 or not _aligned(cache, 16):
            return 0
        if any((s * kv_es) % 16 != 0 for s in cache.stride()[:3]):
            return 0
    if (
        conv_cache.dtype != torch.float16
        or conv_cache.stride(3) != 1
        or not _aligned(conv_cache, 8)
        or any((s % 4) != 0 for s in conv_cache.stride()[:3])
    ):
        return 0
    return int(h_kv)


def _check_dec2_optional(
    h_kv: int,
    r: torch.Tensor | None,
    gate: torch.Tensor | None,
    sinks: torch.Tensor | None,
    rel_t: torch.Tensor | None,
    out: torch.Tensor | None,
) -> bool:
    fp16 = torch.float16
    if r is not None and not _check_tensor(r, fp16, 3, tail=(3 * h_kv, 16), stride_last=1, stride1=16):
        return False
    if gate is not None and not _check_tensor(
        gate, fp16, 2, tail=(3 * h_kv * 128,), stride_last=1, stride0_mod=2, align=4
    ):
        return False
    if sinks is not None and not _check_tensor(sinks, fp16, 2, tail=(3 * h_kv,), stride_last=1):
        return False
    if rel_t is not None and not _check_tensor(rel_t, fp16, 2, tail=(16,), contiguous=True, align=16):
        return False
    if out is not None and not _check_tensor(out, fp16, 2, tail=(3 * h_kv * 128,), contiguous=True, align=8):
        return False
    return True


def _check_dec2_weights(
    h_kv: int,
    k_weight: torch.Tensor,
    v_weight: torch.Tensor,
    k_dynamic: torch.Tensor | None,
    v_dynamic: torch.Tensor | None,
) -> bool:
    if (k_dynamic is None) != (v_dynamic is None):
        return False
    fp16 = torch.float16
    if k_dynamic is None:
        return all(
            _check_tensor(w, fp16, 2, shape=(h_kv * 128, 4), contiguous=True, align=16)
            for w in (k_weight, v_weight)
        )
    assert v_dynamic is not None
    if v_weight.stride() != k_weight.stride():
        return False
    return all(
        _check_tensor(w, fp16, 2, shape=(4, h_kv * 128), stride_last=1, stride0_mod=4, align=8)
        for w in (k_weight, v_weight)
    ) and all(
        _check_tensor(d, fp16, 2, tail=(h_kv * 4,), stride_last=1, stride0_mod=4, align=8)
        for d in (k_dynamic, v_dynamic)
    )


def usable_dec2(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_weight: torch.Tensor,
    v_weight: torch.Tensor,
    k_dynamic: torch.Tensor | None,
    v_dynamic: torch.Tensor | None,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    conv_cache: torch.Tensor,
    positions: torch.Tensor,
    conv_slot_mapping: torch.Tensor,
    kv_slot_mapping: torch.Tensor,
    *,
    r: torch.Tensor | None = None,
    gate: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    rel_t: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> bool:
    """Layout, dtype, and alignment checks for one call (CUDA-graph safe, zero device syncs).

    Accepts BOTH FP16 (`torch.float16`) and FP8 E4M3FN (`torch.uint8` / `torch.float8_e4m3fn`)
    separate paged KV caches, plus both `RingConv` (`N=16`) and paged conv (`N=4`) caches.
    """
    if not dec2_enabled():
        return False
    h_kv = _check_dec2_caches(key_cache, value_cache, conv_cache)
    if h_kv <= 0:
        return False
    fp16 = torch.float16
    if not _check_tensor(q, fp16, 3, tail=(3 * h_kv, 128), stride_last=1, stride1=128, stride0_mod=2, align=4):
        return False
    if not all(
        _check_tensor(t, fp16, 2, tail=(h_kv * 128,), stride_last=1, stride0_mod=2, align=4)
        for t in (k, v)
    ):
        return False
    if not all(_check_tensor(t, torch.int64, 1, stride_last=1) for t in (positions, conv_slot_mapping, kv_slot_mapping)):
        return False
    if not _check_dec2_optional(h_kv, r, gate, sinks, rel_t, out):
        return False
    return _check_dec2_weights(h_kv, k_weight, v_weight, k_dynamic, v_dynamic)


def rel_decode_attention2_cuda(
    q: torch.Tensor,
    r: torch.Tensor,
    q_scale: torch.Tensor,
    r_scale: torch.Tensor,
    tau: torch.Tensor | None,
    rel_t: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    gate: torch.Tensor,
    sinks: torch.Tensor,
    out: torch.Tensor,
    *,
    k: torch.Tensor,
    v: torch.Tensor,
    k_weight: torch.Tensor,
    v_weight: torch.Tensor,
    k_dynamic: torch.Tensor | None,
    v_dynamic: torch.Tensor | None,
    conv_cache: torch.Tensor,
    positions: torch.Tensor,
    conv_block_table: torch.Tensor,
    seq_idx: torch.Tensor,
    conv_slot_mapping: torch.Tensor,
    query_start: torch.Tensor,
    kv_slot_mapping: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_query_len: int,
    num_actual_tokens: int,
    softmax_scale: float,
    window: int,
    num_splits: int,
    qk_clip: float,
    rel_clip: float,
    norm_eps: float,
    eps: float = 1e-6,
) -> None:
    """1-launch fused K/V short conv + cache writes + relative-bias gated decode/verify attention.

    Supports BOTH FP16 (`torch.float16`) and OCP FP8 E4M3FN (`torch.uint8` / `torch.float8_e4m3fn`)
    separate paged KV caches, plus both `RingConv` (`N=16, cmax=1`) and paged conv (`N=4`) caches.
    Rows `>= num_actual_tokens` in `out` are zeroed safely (CUDA-graph safe, zero per-call allocs).
    `window` is 0 for global layers.
    """
    num_tokens, num_heads, head_dim = q.shape
    if num_tokens == 0:
        return
    num_kv_heads = int(key_cache.shape[2])
    num_reqs = int(seq_lens.shape[0])

    if num_splits <= 0:
        num_splits = plan_dec2_splits(
            num_reqs=num_reqs,
            num_kv_heads=num_kv_heads,
            max_query_len=max_query_len,
            is_local=(window > 0),
        )
    assert num_splits >= 1, (
        f"attn_rel_dec2_cuda: invalid num_splits={num_splits} for "
        f"(num_reqs={num_reqs}, num_kv_heads={num_kv_heads}, max_query_len={max_query_len})"
    )

    is_fp8_kv = key_cache.element_size() == 1
    kc_arg = key_cache.view(torch.uint8) if is_fp8_kv else key_cache
    vc_arg = value_cache.view(torch.uint8) if is_fp8_kv else value_cache

    slots = num_splits * num_tokens * num_heads
    o_part, ml_part, counters, fault_flag = preallocate_dec2_workspace(
        device=q.device,
        max_slots=slots,
    )

    dynamic = k_dynamic is not None
    width = int(k_weight.shape[0] if dynamic else k_weight.shape[1])
    conv_scale = (width * (2 if dynamic else 1) + 1) ** -0.5

    max_splits = 80 if num_splits > 40 else 40
    # Use 16 warps for Q >= 3 when it fits the 1-CTA/SM barrier budget and MS == 40; otherwise 8 warps.
    if _NW == 16 and max_query_len >= 3 and max_splits == 40 and (num_splits * num_kv_heads * num_reqs <= MAX_CTAS):
        num_warps = 16
    else:
        num_warps = 8

    ext = load_attn_rel_dec2_ext()
    ext.attn_rel_dec2_forward(
        q,
        r,
        q_scale,
        r_scale,
        tau,
        rel_t,
        kc_arg,
        vc_arg,
        block_table,
        seq_lens,
        cu_seqlens_q,
        gate,
        sinks,
        out,
        o_part,
        ml_part,
        counters,
        fault_flag,
        k,
        v,
        k_weight,
        v_weight,
        k_dynamic,
        v_dynamic,
        conv_cache,
        positions,
        kv_slot_mapping,
        conv_slot_mapping,
        seq_idx,
        query_start,
        conv_block_table,
        int(num_reqs),
        int(max_query_len),
        int(num_actual_tokens),
        int(num_splits),
        int(window),
        float(softmax_scale),
        float(qk_clip),
        float(rel_clip),
        float(eps),
        float(conv_scale),
        float(norm_eps),
        int(_STOP),
        int(num_warps),
        int(max_splits),
        int(_PREFETCH),
    )
