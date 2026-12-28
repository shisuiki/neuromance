# SPDX-License-Identifier: Apache-2.0
"""Volta (sm_70) Hybrid TP4-Attention + EP4-MoE GGUF engine for Unsloth Qwen4-35B-A3B-GGUF (Q4S).

Replaces default TP4 skinny (`I_local=128`, 256 replicated experts) GGUF MoE on
Q4S layers 0..39 (`UD-Q6_K_XL` = `Q6_K`, `UD-Q8_K_XL` & `Q8_0` = `Q8_0`, plus VoltaQ68 `VQ6/VQ8`)
with exact native EP4 (`E_local=64` local experts per TP rank at FULL width `I=512`, `H=2048`,
`top_k=8`, stacked `[gate_0..511, up_0..511]`) and ZERO extra VRAM vs raw GGUF:

  - **M <= 8** (`csrc/q4s_ep4_gguf_fused.cu`): 1-launch persistent 80-CTA x 1024-thread kernel
    fusing router GEMV + exact FP32 softmax top-8 renormalize + EP4 local filter + stacked
    W13/SwiGLU + W2 + slot-order token sum + optional fused `shared_expert` (FP16 / Q8_0 / VQ8).
  - **M = 9..4096** (`csrc/q4s_ep4_route.cu` + `csrc/q4s_ep4_gguf_prefill.cu`):
    cuBLAS FP32 router logits -> fused zero-sync softmax top-8 EP4 bucket sort -> native Volta
    `HMMA.884` GGUF (`Q8_0` / `Q6_K` / `VQ8` / `VQ6`) MoE + optional direct-to-RS-IPC fused
    combine epilogue (`+ shared_out [* sigmoid(gate)]`, `scale_0125`) + automatic large-M
    dequant+cuBLAS crossover when configured.
  - **Zero-copy streaming GPU repack**: `Q4SEp4GgufExperts.load_weights` skips non-local experts
    with zero disk page fault and repacks each local expert on GPU straight into 16-byte-aligned
    split-plane parameters using a transient `< 4 MiB` staging buffer.

Opt out with `Q4S_EP4_GGUF=0` (default ON when `tp_size == 4` on SM70 with GGUF/VQ68 quantization).
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from types import ModuleType
from typing import Any

import torch
from torch import nn

from ._ep4_common import (
    MAX_FUSED_TOKENS,
    Q4S_E as _Q4S_E,
    Q4S_E_LOCAL as _Q4S_E_LOCAL,
    Q4S_H as _Q4S_H,
    Q4S_I as _Q4S_I,
    Q4S_SH_I as _Q4S_SH_I,
    Q4S_TOPK as _Q4S_TOPK,
    Ep4QuantMethod,
    Ep4RunnerStub,
    current_is_padding,
    device_index as _device_index,
    finalize_rs_ipc_view,
    get_ep4_hot_deps,
    get_fused_scratch,
    get_prefill_scratch,
    get_route_scratch,
    import_ep4_block_vllm_syms,
    init_ep4_moe_block_common,
    is_ep4_overlap_shared_enabled,
    is_fused_device_supported as _is_fused_device_supported,
    load_ep4_ext,
    load_ep4_route_ext,
    maybe_all_reduce_partial,
    preallocate_ep4_shared_overlap_state,
    register_vllm_custom_ops,
    run_shared_expert_deferred_gate,
    run_shared_expert_overlapped,
    ep4_shared_smem_bytes,
    select_and_route_ep4_common,
    should_activate_q4s_ep4_common,
    try_acquire_rs_ipc_view,
    use_sm70_decode_graph,
)
from ._utils import env_bool, get_logger, wait_hc_ag_peers_if_needed

log = get_logger("ep4_moe_gguf")

# ---------------------------------------------------------------------------
# Constants & global state
# ---------------------------------------------------------------------------

QTYPE_Q8_0 = 8
QTYPE_Q6_K = 14
QTYPE_VQ6_G64 = 106
QTYPE_VQ8_G64 = 108
_SUPPORTED_QTYPES = (QTYPE_Q8_0, QTYPE_Q6_K, QTYPE_VQ6_G64, QTYPE_VQ8_G64)

SH_MODE_NONE = 0
SH_MODE_FP16 = 1
SH_MODE_Q8_0 = 2
SH_MODE_VQ8_G64 = 3

_EXT_FUSED_NAME = "q4s_ep4_gguf_fused"
_EXT_PREFILL_NAME = "q4s_ep4_gguf_prefill"

# Per-device persistent scratch buffers (zero allocs during CUDA graph capture):
_FUSED_SCRATCH: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_ROUTE_SCRATCH: dict[int, dict[str, torch.Tensor]] = {}
_PREFILL_SCRATCH: dict[int, dict[str, torch.Tensor]] = {}
_REPACK_STAGE: dict[int, torch.Tensor] = {}

_EP4_GGUF_EXPERTS: dict[str, Q4SEp4GgufExperts] = {}
_EP4_GGUF_BLOCKS: dict[str, Any] = {}
_GGUF_PREFILL_HOT_DEPS: dict[str, Any] | None = None
_LOGGED_GGUF_RS_IPC = False

_INSTALLED = False
_CUSTOM_OP_REGISTERED = False


def is_ep4_gguf_enabled() -> bool:
    return env_bool("Q4S_EP4_GGUF", True)


def is_ep4_gguf_fused_enabled() -> bool:
    return env_bool("Q4S_EP4_GGUF_FUSED", True)


def is_ep4_gguf_fuse_shared_enabled() -> bool:
    return env_bool("Q4S_EP4_GGUF_FUSE_SHARED", True)


def _prealloc_tokens() -> int:
    return max(64, int(os.environ.get("Q4S_EP4_GGUF_PREALLOC_TOKENS", "512")))


def _chunk_cap() -> int:
    return max(256, int(os.environ.get("Q4S_EP4_GGUF_CHUNK_CAP", "2048")))


def _cublas_crossover_min_m(w13_type: int, w2_type: int) -> int:
    """Minimum M for automatic dequant+cuBLAS (mode=5) crossover outside CUDA graph capture."""
    env = os.environ.get("Q4S_EP4_GGUF_CUBLAS_MIN_M")
    if env is not None:
        return int(env)
    del w13_type, w2_type
    return 0


# ---------------------------------------------------------------------------
# CUDA extension loaders & scratch management
# ---------------------------------------------------------------------------


def load_ep4_gguf_fused_ext(verbose: bool = False, force_rebuild: bool = False) -> ModuleType:
    return load_ep4_ext(
        _EXT_FUSED_NAME, "q4s_ep4_gguf_fused.cu", verbose=verbose, force_rebuild=force_rebuild
    )


def load_ep4_gguf_prefill_ext(verbose: bool = False, force_rebuild: bool = False) -> ModuleType:
    return load_ep4_ext(
        _EXT_PREFILL_NAME,
        "q4s_ep4_gguf_prefill.cu",
        watch_headers=("q4s_ep4_prefill_common.cuh",),
        verbose=verbose,
        force_rebuild=force_rebuild,
    )


def _get_repack_stage(device: torch.device, nbytes: int) -> torch.Tensor:
    dev, idx = _device_index(device)
    buf = _REPACK_STAGE.get(idx)
    if buf is None or buf.numel() < nbytes:
        buf = torch.empty((max(nbytes, 2 * 1024 * 1024),), dtype=torch.uint8, device=dev)
        _REPACK_STAGE[idx] = buf
    return buf[:nbytes]


def _free_repack_stage(device: torch.device | None = None) -> None:
    if device is None:
        _REPACK_STAGE.clear()
        return
    _, idx = _device_index(device)
    _REPACK_STAGE.pop(idx, None)


def _get_fused_scratch(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return get_fused_scratch(
        _FUSED_SCRATCH,
        device,
        label="q4s_ep4_gguf_fused",
        prealloc_hint="preallocate_ep4_gguf_fused_scratch",
    )


def preallocate_ep4_gguf_fused_scratch(device: torch.device | str | int | None = None) -> None:
    dev, idx = _device_index(device)
    _get_fused_scratch(dev)
    if _is_fused_device_supported(dev):
        load_ep4_gguf_fused_ext().init_q4s_ep4_gguf_fused(idx)


def _get_route_scratch(
    device: torch.device, min_slots: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return get_route_scratch(
        _ROUTE_SCRATCH,
        device,
        min_slots,
        prealloc_tokens=_prealloc_tokens(),
        env_var="Q4S_EP4_GGUF_PREALLOC_TOKENS",
    )


def preallocate_ep4_route_scratch(
    device: torch.device | str | int | None = None,
    max_tokens: int | None = None,
) -> None:
    dev, _ = _device_index(device)
    toks = _prealloc_tokens() if max_tokens is None else max_tokens
    _get_route_scratch(dev, toks * _Q4S_TOPK)


def _get_prefill_scratch(
    device: torch.device,
    n13: int,
    h: int,
    inter: int,
    e_local: int,
    num_slots: int,
    mode: int,
    combine: bool,
):
    return get_prefill_scratch(
        _PREFILL_SCRATCH,
        device,
        n13,
        h,
        inter,
        e_local,
        num_slots,
        mode,
        combine,
        label="q4s_ep4_gguf_prefill",
        prealloc_hint="preallocate_ep4_gguf_prefill_scratch",
        env_var="Q4S_EP4_GGUF_PREALLOC_TOKENS",
        inv_perm_in_mode5=True,
    )


def preallocate_ep4_gguf_prefill_scratch(
    device: torch.device | str | int | None = None,
    *,
    h: int = _Q4S_H,
    inter: int = _Q4S_I,
    e_local: int = _Q4S_E_LOCAL,
    max_tokens: int | None = None,
    topk: int = _Q4S_TOPK,
) -> None:
    dev, _ = _device_index(device)
    toks = _prealloc_tokens() if max_tokens is None else max_tokens
    _get_prefill_scratch(dev, 2 * inter, h, inter, e_local, toks * topk, 0, True)
    if is_ep4_overlap_shared_enabled():
        preallocate_ep4_shared_overlap_state(dev)


# ---------------------------------------------------------------------------
# Low-level CUDA kernel Python wrappers
# ---------------------------------------------------------------------------


def repack_q8_0_raw_to_split(
    raw_u8: torch.Tensor,
    out_q: torch.Tensor | None = None,
    out_d: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Repack raw GGUF Q8_0 `[N, (K/32)*34]` uint8 -> linear split `(q [N,K] i8, d [N,K/32] f16)`."""
    raw_u8 = raw_u8.contiguous()
    assert raw_u8.is_cuda and raw_u8.dtype == torch.uint8 and raw_u8.ndim == 2
    n, row_bytes = int(raw_u8.shape[0]), int(raw_u8.shape[1])
    assert row_bytes % 34 == 0, f"Invalid Q8_0 row_bytes={row_bytes}"
    nblocks = row_bytes // 34
    if out_q is None:
        out_q = torch.empty((n, nblocks * 32), dtype=torch.int8, device=raw_u8.device)
    if out_d is None:
        out_d = torch.empty((n, nblocks), dtype=torch.float16, device=raw_u8.device)
    load_ep4_gguf_fused_ext().repack_q8_0_raw_to_split(raw_u8, out_q, out_d)
    return out_q, out_d


def repack_q8_0_raw_to_tiled(
    raw_u8: torch.Tensor,
    out_q: torch.Tensor | None = None,
    out_d: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Repack raw GGUF Q8_0 `[N, (K/32)*34]` uint8 -> 32-col HMMA-tiled split `(q, d)` on GPU."""
    raw_u8 = raw_u8.contiguous()
    assert raw_u8.is_cuda and raw_u8.dtype == torch.uint8 and raw_u8.ndim == 2
    n, row_bytes = int(raw_u8.shape[0]), int(raw_u8.shape[1])
    assert n % 32 == 0 and row_bytes % 34 == 0, f"Invalid Q8_0 shape ({n}, {row_bytes})"
    nblocks = row_bytes // 34
    if out_q is None:
        out_q = torch.empty((n, nblocks * 32), dtype=torch.int8, device=raw_u8.device)
    if out_d is None:
        out_d = torch.empty((n, nblocks), dtype=torch.float16, device=raw_u8.device)
    load_ep4_gguf_fused_ext().repack_q8_0_raw_to_tiled(raw_u8, out_q, out_d)
    return out_q, out_d


def repack_q6_k_raw_to_tiled(
    raw_u8: torch.Tensor,
    out_ql: torch.Tensor | None = None,
    out_qh: torch.Tensor | None = None,
    out_sc: torch.Tensor | None = None,
    out_d: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Repack raw GGUF Q6_K `[N, (K/256)*210]` uint8 -> 32-col HMMA-tiled split `(ql, qh, sc, d)`."""
    raw_u8 = raw_u8.contiguous()
    assert raw_u8.is_cuda and raw_u8.dtype == torch.uint8 and raw_u8.ndim == 2
    n, row_bytes = int(raw_u8.shape[0]), int(raw_u8.shape[1])
    assert n % 32 == 0 and row_bytes % 210 == 0, f"Invalid Q6_K shape ({n}, {row_bytes})"
    nsb = row_bytes // 210
    k = nsb * 256
    if out_ql is None:
        out_ql = torch.empty((n, k // 2), dtype=torch.uint8, device=raw_u8.device)
    if out_qh is None:
        out_qh = torch.empty((n, k // 4), dtype=torch.uint8, device=raw_u8.device)
    if out_sc is None:
        out_sc = torch.empty((n, k // 16), dtype=torch.int8, device=raw_u8.device)
    if out_d is None:
        out_d = torch.empty((n, nsb), dtype=torch.float16, device=raw_u8.device)
    load_ep4_gguf_fused_ext().repack_q6_k_raw_to_tiled(raw_u8, out_ql, out_qh, out_sc, out_d)
    return out_ql, out_qh, out_sc, out_d


def repack_vq8_split_to_tiled(
    q_i8: torch.Tensor,
    d_f16: torch.Tensor,
    out_q: torch.Tensor | None = None,
    out_d: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Repack linear split VQ8 G=64 `(q [N,K] i8, d [N,K/64] f16)` -> 32-col HMMA-tiled split."""
    q_c = q_i8.contiguous()
    d_c = d_f16.contiguous()
    n, k = int(q_c.shape[0]), int(q_c.shape[1])
    if out_q is None:
        out_q = torch.empty((n, k), dtype=torch.int8, device=q_c.device)
    if out_d is None:
        out_d = torch.empty((n, k // 64), dtype=torch.float16, device=q_c.device)
    load_ep4_gguf_fused_ext().repack_vq8_split_to_tiled(q_c, d_c, out_q, out_d)
    return out_q, out_d


def repack_vq6_split_to_tiled(
    q4: torch.Tensor,
    q2: torch.Tensor,
    dm_f16: torch.Tensor,
    out_ql: torch.Tensor | None = None,
    out_qh: torch.Tensor | None = None,
    out_dm: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Repack linear split VQ6 G=64 `(q4, q2, dm)` -> 32-col HMMA-tiled split."""
    q4_c = q4.contiguous()
    q2_c = q2.contiguous()
    dm_c = dm_f16.contiguous()
    n, k = int(q4_c.shape[0]), int(q4_c.shape[1]) * 2
    if out_ql is None:
        out_ql = torch.empty((n, k // 2), dtype=torch.uint8, device=q4_c.device)
    if out_qh is None:
        out_qh = torch.empty((n, k // 4), dtype=torch.uint8, device=q4_c.device)
    if out_dm is None:
        out_dm = torch.empty((n, (k // 64) * 2), dtype=torch.float16, device=q4_c.device)
    load_ep4_gguf_fused_ext().repack_vq6_split_to_tiled(q4_c, q2_c, dm_c, out_ql, out_qh, out_dm)
    return out_ql, out_qh, out_dm


def select_and_route_ep4_cuda(
    logits: torch.Tensor,
    expert_lo: int,
    expert_hi: int,
    topk: int = _Q4S_TOPK,
    is_padding: torch.Tensor | None = None,
    *,
    return_local_counts: bool = True,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
]:
    """Fused FP32 softmax + top-k + renormalize + zero-sync EP=4 bucket sort (`q4s_ep4_route.cu`)."""
    return select_and_route_ep4_common(
        logits,
        expert_lo,
        expert_hi,
        topk,
        is_padding,
        return_local_counts=return_local_counts,
        small_m_max=32,
        get_route_scratch_fn=_get_route_scratch,
    )


def is_ep4_gguf_fused_eligible(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    w13_type: int,
    w2_type: int,
    expert_lo: int,
    expert_hi: int,
) -> bool:
    if not is_ep4_gguf_fused_enabled():
        return False
    if not (
        x.is_cuda
        and x.dtype == torch.float16
        and x.ndim == 2
        and 1 <= x.shape[0] <= MAX_FUSED_TOKENS
        and x.shape[1] == _Q4S_H
    ):
        return False
    if not _is_fused_device_supported(x.device):
        return False
    return (
        gate_weight.dtype == torch.float16
        and tuple(gate_weight.shape) == (_Q4S_E, _Q4S_H)
        and w13_type in _SUPPORTED_QTYPES
        and w2_type in _SUPPORTED_QTYPES
        and expert_lo >= 0
        and expert_hi <= _Q4S_E
        and 1 <= (expert_hi - expert_lo) <= _Q4S_E_LOCAL
    )


def ep4_gguf_moe_fused_cuda(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    w13_type: int,
    w13_p0: torch.Tensor,
    w13_p1: torch.Tensor | None,
    w13_p2: torch.Tensor | None,
    w13_d: torch.Tensor,
    w2_type: int,
    w2_p0: torch.Tensor,
    w2_p1: torch.Tensor | None,
    w2_p2: torch.Tensor | None,
    w2_d: torch.Tensor,
    expert_lo: int,
    expert_hi: int,
    is_padding: torch.Tensor | None = None,
    *,
    sh_mode: int = SH_MODE_NONE,
    sh_gu_w: torch.Tensor | None = None,
    sh_gu_d: torch.Tensor | None = None,
    sh_dn_w: torch.Tensor | None = None,
    sh_dn_d: torch.Tensor | None = None,
    sh_gt_w: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run 1-launch persistent Volta sm_70 Q4S EP=4 GGUF MoE (+ optional shared_expert) for `M <= 8`."""
    m = int(x.shape[0])
    if out is None:
        out = torch.empty((m, _Q4S_H), dtype=torch.float16, device=x.device)
    if m == 0:
        return out

    ext = load_ep4_gguf_fused_ext()
    logits, act, counters = _get_fused_scratch(x.device)
    pad = is_padding.contiguous() if is_padding is not None else None

    ext.ep4_gguf_moe_fused_sm70(
        x.contiguous(),
        gate_weight.contiguous(),
        pad,
        int(w13_type),
        w13_p0.contiguous(),
        w13_p1.contiguous() if w13_p1 is not None else None,
        w13_p2.contiguous() if w13_p2 is not None else None,
        w13_d.contiguous(),
        int(w2_type),
        w2_p0.contiguous(),
        w2_p1.contiguous() if w2_p1 is not None else None,
        w2_p2.contiguous() if w2_p2 is not None else None,
        w2_d.contiguous(),
        int(sh_mode),
        sh_gu_w.contiguous() if sh_gu_w is not None else None,
        sh_gu_d.contiguous() if sh_gu_d is not None else None,
        sh_dn_w.contiguous() if sh_dn_w is not None else None,
        sh_dn_d.contiguous() if sh_dn_d is not None else None,
        sh_gt_w.contiguous() if sh_gt_w is not None else None,
        logits,
        act,
        counters,
        out,
        int(expert_lo),
        int(expert_hi),
    )
    return out


def run_gguf_experts_prefill_cuda(
    x: torch.Tensor,
    w13_type: int,
    w13_p0: torch.Tensor,
    w13_p1: torch.Tensor | None,
    w13_p2: torch.Tensor | None,
    w13_d: torch.Tensor,
    w2_type: int,
    w2_p0: torch.Tensor,
    w2_p1: torch.Tensor | None,
    w2_p2: torch.Tensor | None,
    w2_d: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    *,
    precomputed_route: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    combine: bool = True,
    mode: int | None = None,
    shared_out: torch.Tensor | None = None,
    shared_gate_logits: torch.Tensor | None = None,
    scale_0125: bool = False,
    out: torch.Tensor | None = None,
    shared_ready_event: int = 0,
) -> torch.Tensor:
    """Native Volta sm_70 HMMA.884 (or mode=5 cuBLAS) Q4S EP=4 GGUF MoE for `M = 1..4096`."""
    ext = load_ep4_gguf_prefill_ext()
    num_tokens, hidden = int(x.shape[0]), int(x.shape[1])
    topk = int(ids.shape[1])
    num_local = int(w2_d.shape[0])
    n13 = int(w13_d.shape[1])
    inter = n13 // 2

    if out is None:
        out_shape = (num_tokens, hidden) if combine else (num_tokens * topk, hidden)
        out = torch.empty(out_shape, dtype=torch.float16, device=x.device)
    if num_tokens == 0:
        return out

    if mode is None:
        cb_min = _cublas_crossover_min_m(w13_type, w2_type)
        exec_mode = (
            5 if (cb_min > 0 and num_tokens >= cb_min and not torch.cuda.is_current_stream_capturing()) else 0
        )
    else:
        exec_mode = int(mode)

    s_total = num_tokens * topk
    wb0, tile_desc, tile_count, inter_buf, y2_buf, inv_perm, counts, base = _get_prefill_scratch(
        x.device, n13, hidden, inter, num_local, s_total, exec_mode, combine
    )

    if precomputed_route is not None:
        perm, gids, goff = precomputed_route
        perm = perm.contiguous()
        gids = gids.contiguous()
        goff = goff.contiguous()
    else:
        max_g = min(s_total, num_local)
        perm = torch.empty((s_total,), dtype=torch.int32, device=x.device)
        gids = torch.empty((max_g,), dtype=torch.int32, device=x.device)
        goff = torch.empty((max_g + 1,), dtype=torch.int32, device=x.device)
        rank_buf = torch.empty((s_total,), dtype=torch.int32, device=x.device)
        ext.q4s_gguf_route_from_ids(
            ids.contiguous(), perm, gids, goff, counts, base, rank_buf, num_local
        )

    fwd_args = (
        x.contiguous(),
        int(w13_type),
        w13_p0.contiguous(),
        w13_p1.contiguous() if w13_p1 is not None else None,
        w13_p2.contiguous() if w13_p2 is not None else None,
        w13_d.contiguous(),
        int(w2_type),
        w2_p0.contiguous(),
        w2_p1.contiguous() if w2_p1 is not None else None,
        w2_p2.contiguous() if w2_p2 is not None else None,
        w2_d.contiguous(),
        perm,
        gids,
        goff,
        weights.reshape(-1).contiguous(),
        wb0,
        tile_desc,
        tile_count,
        inter_buf,
        y2_buf,
        inv_perm,
        out,
        shared_out.contiguous() if shared_out is not None else None,
        shared_gate_logits.contiguous() if shared_gate_logits is not None else None,
        topk,
        bool(combine),
        bool(scale_0125),
        exec_mode,
    )
    if shared_ready_event:
        ext.q4s_ep4_gguf_prefill_moe_forward(*fwd_args, int(shared_ready_event))
    else:
        ext.q4s_ep4_gguf_prefill_moe_forward(*fwd_args)
    return out


# ---------------------------------------------------------------------------
# Internal execution helpers & TorchDynamo-safe custom ops
# ---------------------------------------------------------------------------


def _get_gguf_prefill_hot_deps() -> dict[str, Any]:
    global _GGUF_PREFILL_HOT_DEPS
    if _GGUF_PREFILL_HOT_DEPS is None:
        _GGUF_PREFILL_HOT_DEPS = {**get_ep4_hot_deps(), "chunk_cap": _chunk_cap()}
    return _GGUF_PREFILL_HOT_DEPS


def _run_q4s_ep4_gguf_chunk(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    experts: Q4SEp4GgufExperts,
    is_padding: torch.Tensor | None,
    *,
    shared_out: torch.Tensor | None = None,
    shared_gate_logits: torch.Tensor | None = None,
    scale_0125: bool = False,
    out: torch.Tensor | None = None,
    shared_ready_event: int = 0,
) -> torch.Tensor:
    if (
        shared_out is None
        and not scale_0125
        and out is None
        and is_ep4_gguf_fused_eligible(
            x,
            gate_weight,
            experts.w13_qtype,
            experts.w2_qtype,
            experts.expert_lo,
            experts.expert_hi,
        )
    ):
        return ep4_gguf_moe_fused_cuda(
            x,
            gate_weight,
            experts.w13_qtype,
            experts.w13_p0,
            experts.w13_p1,
            experts.w13_p2,
            experts.w13_d,
            experts.w2_qtype,
            experts.w2_p0,
            experts.w2_p1,
            experts.w2_p2,
            experts.w2_d,
            experts.expert_lo,
            experts.expert_hi,
            is_padding=is_padding,
        )

    if x.dtype == gate_weight.dtype == torch.float16:
        logits = torch.mm(x, gate_weight.t(), out_dtype=torch.float32)
    else:
        logits = torch.mm(x.float(), gate_weight.float().t())
    ids, route_weights, _s2d, perm, gids, goff, _lc = select_and_route_ep4_cuda(
        logits,
        experts.expert_lo,
        experts.expert_hi,
        topk=_Q4S_TOPK,
        is_padding=is_padding,
        return_local_counts=False,
    )
    return run_gguf_experts_prefill_cuda(
        x,
        experts.w13_qtype,
        experts.w13_p0,
        experts.w13_p1,
        experts.w13_p2,
        experts.w13_d,
        experts.w2_qtype,
        experts.w2_p0,
        experts.w2_p1,
        experts.w2_p2,
        experts.w2_d,
        ids,
        route_weights,
        precomputed_route=(perm, gids, goff),
        combine=True,
        shared_out=shared_out,
        shared_gate_logits=shared_gate_logits,
        scale_0125=scale_0125,
        out=out,
        shared_ready_event=shared_ready_event,
    )


def _match_split_shared_pair(
    gu_q: Any, gu_d: Any, dn_q: Any, dn_d: Any, group_size: int
) -> bool:
    return (
        isinstance(gu_q, torch.Tensor)
        and isinstance(gu_d, torch.Tensor)
        and isinstance(dn_q, torch.Tensor)
        and isinstance(dn_d, torch.Tensor)
        and gu_q.is_cuda
        and gu_q.dtype == dn_q.dtype == torch.int8
        and gu_d.dtype == dn_d.dtype == torch.float16
        and tuple(gu_q.shape) == (2 * _Q4S_SH_I, _Q4S_H)
        and tuple(gu_d.shape) == (2 * _Q4S_SH_I, _Q4S_H // group_size)
        and tuple(dn_q.shape) == (_Q4S_H, _Q4S_SH_I)
        and tuple(dn_d.shape) == (_Q4S_H, _Q4S_SH_I // group_size)
    )


def _extract_fused_shared_weights(
    block: Any,
) -> tuple[
    int,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor,
] | None:
    """Return `(sh_mode, sh_gu_w, sh_gu_d, sh_dn_w, sh_dn_d, sh_gt_w)` if FP16/Q8_0/VQ8 fusable."""
    if not is_ep4_gguf_fuse_shared_enabled():
        return None
    sh = getattr(block, "shared_expert", None)
    gt = getattr(block, "shared_expert_gate", None)
    if sh is None or gt is None:
        return None
    gu_proj = getattr(sh, "gate_up_proj", None)
    dn_proj = getattr(sh, "down_proj", None)
    if (
        gu_proj is None
        or dn_proj is None
        or getattr(gu_proj, "bias", None) is not None
        or getattr(dn_proj, "bias", None) is not None
        or getattr(gt, "bias", None) is not None
    ):
        return None
    gt_w = getattr(gt, "weight", None)
    if not (
        isinstance(gt_w, torch.Tensor)
        and gt_w.is_cuda
        and gt_w.dtype == torch.float16
        and tuple(gt_w.shape) == (1, _Q4S_H)
    ):
        return None

    # Case 1: FP16 shared_expert (UD-Q8_K_XL).
    gu_w = getattr(gu_proj, "weight", None)
    dn_w = getattr(dn_proj, "weight", None)
    if (
        isinstance(gu_w, torch.Tensor)
        and isinstance(dn_w, torch.Tensor)
        and gu_w.is_cuda
        and dn_w.is_cuda
        and gu_w.dtype == dn_w.dtype == torch.float16
        and tuple(gu_w.shape) == (2 * _Q4S_SH_I, _Q4S_H)
        and tuple(dn_w.shape) == (_Q4S_H, _Q4S_SH_I)
    ):
        return SH_MODE_FP16, gu_w, None, dn_w, None, gt_w

    # Case 2: Split-plane Q8_0 shared_expert (from gguf_dense or captured pre-postprocess).
    gu_q = getattr(gu_proj, "_q4s_q8_0_q", None)
    gu_d = getattr(gu_proj, "_q4s_q8_0_d", None)
    dn_q = getattr(dn_proj, "_q4s_q8_0_q", None)
    dn_d = getattr(dn_proj, "_q4s_q8_0_d", None)
    if gu_q is None:
        gu_q, gu_d = getattr(block, "_q4s_sh_gu_q", None), getattr(block, "_q4s_sh_gu_d", None)
    if dn_q is None:
        dn_q, dn_d = getattr(block, "_q4s_sh_dn_q", None), getattr(block, "_q4s_sh_dn_d", None)
    if _match_split_shared_pair(gu_q, gu_d, dn_q, dn_d, 32):
        return SH_MODE_Q8_0, gu_q, gu_d, dn_q, dn_d, gt_w

    # Case 3: Split-plane VoltaQ68 VQ8 G=64 shared_expert.
    vgu_q, vgu_d = getattr(gu_proj, "vq_q8", None), getattr(gu_proj, "vq_d", None)
    vdn_q, vdn_d = getattr(dn_proj, "vq_q8", None), getattr(dn_proj, "vq_d", None)
    if _match_split_shared_pair(vgu_q, vgu_d, vdn_q, vdn_d, 64):
        return SH_MODE_VQ8_G64, vgu_q, vgu_d, vdn_q, vdn_d, gt_w

    return None


def _try_run_fused_gguf_m8(
    block: Any, x_c: torch.Tensor, is_padding: torch.Tensor | None
) -> torch.Tensor | None:
    experts: Q4SEp4GgufExperts = block.experts
    sh_info = _extract_fused_shared_weights(block)
    if sh_info is None or not is_ep4_gguf_fused_eligible(
        x_c,
        block.gate.weight,
        experts.w13_qtype,
        experts.w2_qtype,
        experts.expert_lo,
        experts.expert_hi,
    ):
        return None
    sh_mode, sh_gu_w, sh_gu_d, sh_dn_w, sh_dn_d, sh_gt_w = sh_info
    return ep4_gguf_moe_fused_cuda(
        x_c,
        block.gate.weight,
        experts.w13_qtype,
        experts.w13_p0,
        experts.w13_p1,
        experts.w13_p2,
        experts.w13_d,
        experts.w2_qtype,
        experts.w2_p0,
        experts.w2_p1,
        experts.w2_p2,
        experts.w2_d,
        experts.expert_lo,
        experts.expert_hi,
        is_padding=is_padding,
        sh_mode=sh_mode,
        sh_gu_w=sh_gu_w,
        sh_gu_d=sh_gu_d,
        sh_dn_w=sh_dn_w,
        sh_dn_d=sh_dn_d,
        sh_gt_w=sh_gt_w,
    )


def _q4s_ep4_gguf_moe_impl(x: torch.Tensor, gate_weight: torch.Tensor, experts_key: str) -> torch.Tensor:
    experts = _EP4_GGUF_EXPERTS[experts_key]
    x_c = x if x.is_contiguous() else x.contiguous()
    num_tokens = int(x_c.shape[0])
    if num_tokens == 0:
        return x_c.new_empty(x_c.shape)

    is_padding = current_is_padding()
    cap = _chunk_cap()
    if num_tokens <= cap:
        return _run_q4s_ep4_gguf_chunk(x_c, gate_weight, experts, is_padding)

    out = torch.empty_like(x_c)
    for t0 in range(0, num_tokens, cap):
        t1 = min(t0 + cap, num_tokens)
        pad_c = None if is_padding is None else is_padding[t0:t1]
        out[t0:t1] = _run_q4s_ep4_gguf_chunk(x_c[t0:t1].contiguous(), gate_weight, experts, pad_c)
    return out


def _q4s_ep4_gguf_moe_fake(x: torch.Tensor, gate_weight: torch.Tensor, experts_key: str) -> torch.Tensor:
    del gate_weight, experts_key
    return x.new_empty(x.shape)


def _q4s_ep4_gguf_partial_impl(x: torch.Tensor, block_key: str) -> torch.Tensor:
    """Dynamo-opaque EP4 GGUF MoE + shared_expert returning unreduced local partial."""
    block = _EP4_GGUF_BLOCKS[block_key]
    x_c = x if x.is_contiguous() else x.contiguous()
    m = int(x_c.shape[0])
    if m == 0:
        return x_c.new_empty(x_c.shape)

    is_padding = current_is_padding()
    fused = _try_run_fused_gguf_m8(block, x_c, is_padding)
    if fused is not None:
        return fused

    experts: Q4SEp4GgufExperts = block.experts
    cap = _chunk_cap()
    if m <= cap:
        if block.shared_expert is not None and x_c.dtype == torch.float16:
            sh_full, sh_ev = run_shared_expert_overlapped(block, x_c, m=m, use_q8_smem=True)
        else:
            sh_full, sh_ev = None, 0
        return _run_q4s_ep4_gguf_chunk(
            x_c,
            block.gate.weight,
            experts,
            is_padding,
            shared_out=sh_full,
            shared_ready_event=sh_ev,
        )

    sh_full = (
        block.shared_expert(x_c)
        if (block.shared_expert is not None and x_c.dtype == torch.float16)
        else None
    )

    if sh_full is not None and not sh_full.is_contiguous():
        sh_full = sh_full.contiguous()
    out = torch.empty_like(x_c)
    for t0 in range(0, m, cap):
        t1 = min(t0 + cap, m)
        pad_c = None if is_padding is None else is_padding[t0:t1]
        _run_q4s_ep4_gguf_chunk(
            x_c[t0:t1],
            block.gate.weight,
            experts,
            pad_c,
            shared_out=sh_full[t0:t1] if sh_full is not None else None,
            out=out[t0:t1],
        )
    return out


def _q4s_ep4_gguf_partial_fake(x: torch.Tensor, block_key: str) -> torch.Tensor:
    del block_key
    return x.new_empty(x.shape)


def _q4s_ep4_gguf_moe_block_fused_impl(x: torch.Tensor, block_key: str) -> torch.Tensor:
    """Dynamo-opaque decode EP4 GGUF MoE + fused FP16/Q8_0/VQ8 shared_expert partial for LL HCX."""
    block = _EP4_GGUF_BLOCKS[block_key]
    x_c = x if x.is_contiguous() else x.contiguous()
    m = int(x_c.shape[0])
    if m == 0:
        return x_c.new_empty(x_c.shape)

    is_padding = current_is_padding()
    fused = _try_run_fused_gguf_m8(block, x_c, is_padding)
    if fused is not None:
        return fused

    experts: Q4SEp4GgufExperts = block.experts
    if block.shared_expert is not None and MAX_FUSED_TOKENS < m <= _chunk_cap():
        sh, sh_ev = run_shared_expert_overlapped(block, x_c, m=m, use_q8_smem=True)
        combined = _run_q4s_ep4_gguf_chunk(
            x_c,
            block.gate.weight,
            experts,
            is_padding,
            shared_out=sh,
            shared_ready_event=sh_ev,
        )
    else:
        routed_partial = experts(x_c, block.gate.weight)
        combined = (
            routed_partial + block.shared_expert(x_c)
            if block.shared_expert is not None
            else routed_partial
        )
    return maybe_all_reduce_partial(combined, m, _get_gguf_prefill_hot_deps())


def _q4s_ep4_gguf_moe_block_fused_fake(x: torch.Tensor, block_key: str) -> torch.Tensor:
    del block_key
    return torch.empty_like(x)


def _q4s_ep4_gguf_moe_block_pair_impl(
    x: torch.Tensor, block_key: str
) -> tuple[torch.Tensor, torch.Tensor]:
    block = _EP4_GGUF_BLOCKS[block_key]
    return block.experts(x, block.gate.weight), block.shared_expert(x)


def _q4s_ep4_gguf_moe_block_pair_fake(
    x: torch.Tensor, block_key: str
) -> tuple[torch.Tensor, torch.Tensor]:
    del block_key
    return torch.empty_like(x), torch.empty_like(x)


def _shared_expert_handles_ag(block: Any, shared_mlp: Any, unquant_cls: Any) -> bool:
    cached_ag = getattr(block, "_q4s_shared_handles_ag", None)
    if cached_ag is None:
        gu_proj = getattr(shared_mlp, "gate_up_proj", None)
        dn_proj = getattr(shared_mlp, "down_proj", None)
        if getattr(gu_proj, "_q4s_q8_0_ready", False):
            cached_ag = True
        elif unquant_cls is not None:
            cached_ag = (
                type(getattr(dn_proj, "quant_method", None)) is unquant_cls
                and type(getattr(gu_proj, "quant_method", None)) is unquant_cls
            )
        else:
            cached_ag = False
        block._q4s_shared_handles_ag = cached_ag
    return bool(cached_ag)


def _q4s_ep4_gguf_moe_block_prefill_impl(x: torch.Tensor, block_key: str) -> torch.Tensor:
    """Dynamo-opaque prefill/general EP4 GGUF MoE + shared_expert partial (with HC RS-IPC)."""
    global _LOGGED_GGUF_RS_IPC
    d = _get_gguf_prefill_hot_deps()

    block = _EP4_GGUF_BLOCKS[block_key]
    experts: Q4SEp4GgufExperts = block.experts
    x_c = x if x.is_contiguous() else x.contiguous()
    rows = int(x_c.shape[0])
    if rows == 0:
        return x_c.new_empty(x_c.shape)

    wait_hc_ag = d["wait_hc_ag"]
    shared_mlp = block.shared_expert
    shared_handles_ag = (
        shared_mlp is not None
        and rows > 64
        and _shared_expert_handles_ag(block, shared_mlp, d["unquant_cls"])
    )
    if not shared_handles_ag and wait_hc_ag is not None:
        wait_hc_ag(x_c)

    is_padding = current_is_padding(d)
    cap = d["chunk_cap"]
    if (
        torch.cuda.is_current_stream_capturing()
        and shared_mlp is not None
        and MAX_FUSED_TOKENS < rows <= cap
        and x_c.dtype == torch.float16
    ):
        sh, sh_ev = run_shared_expert_overlapped(block, x_c, m=rows, use_q8_smem=True)
        combined = _run_q4s_ep4_gguf_chunk(
            x_c,
            block.gate.weight,
            experts,
            is_padding,
            shared_out=sh,
            shared_ready_event=sh_ev,
        )
        return maybe_all_reduce_partial(combined, rows, d)

    sh, pending_gl = run_shared_expert_deferred_gate(shared_mlp, x_c, d["pop_pending_gl"])
    if wait_hc_ag is not None:
        wait_hc_ag(x_c)

    def _run_prefill_chunks(dst: torch.Tensor, padded_end: int, scale_0125: bool) -> None:
        for t0 in range(0, rows, cap):
            t1 = min(t0 + cap, rows)
            out_end = padded_end if t1 == rows else t1
            pad_c = None if is_padding is None else is_padding[t0:t1]
            _run_q4s_ep4_gguf_chunk(
                x_c[t0:t1].contiguous(),
                block.gate.weight,
                experts,
                pad_c,
                shared_out=sh[t0:t1] if sh is not None else None,
                shared_gate_logits=pending_gl[t0:t1] if pending_gl is not None else None,
                scale_0125=scale_0125,
                out=dst[t0:out_end],
            )

    # Zero-copy direct-to-RS-IPC prestaging when HC sequence-parallel prefill is active.
    if not torch.cuda.is_current_stream_capturing():
        rs_acq = try_acquire_rs_ipc_view(
            rows, bool(getattr(experts, "_hc_prefill_peer_consumer", False)), d
        )
        if rs_acq is not None:
            owner, ipc_view, padded_rows = rs_acq
            _run_prefill_chunks(ipc_view, padded_rows, scale_0125=True)
            out = finalize_rs_ipc_view(owner, ipc_view, rows)
            if not _LOGGED_GGUF_RS_IPC:
                _LOGGED_GGUF_RS_IPC = True
                log.info(
                    "q4sfuse.ep4_moe_gguf: SM70 EP4 GGUF prefill MoE direct-to-RS-IPC "
                    "(E_local=64, I=512, fused shared+routed*0.125f) enabled."
                )
            return out

    if rows <= MAX_FUSED_TOKENS and sh is None:
        combined = _run_q4s_ep4_gguf_chunk(x_c, block.gate.weight, experts, is_padding)
    else:
        combined = torch.empty((rows, _Q4S_H), dtype=torch.float16, device=x_c.device)
        _run_prefill_chunks(combined, rows, scale_0125=False)

    return maybe_all_reduce_partial(combined, rows, d)


def _q4s_ep4_gguf_moe_block_prefill_fake(x: torch.Tensor, block_key: str) -> torch.Tensor:
    del block_key
    return torch.empty_like(x)


def _ensure_custom_op() -> None:
    global _CUSTOM_OP_REGISTERED
    if _CUSTOM_OP_REGISTERED:
        return
    _CUSTOM_OP_REGISTERED = True
    register_vllm_custom_ops(
        [
            (
                "q4s_ep4_gguf_moe",
                "q4s_ep4_gguf_moe(Tensor x, Tensor gate_weight, str experts_key) -> Tensor",
                _q4s_ep4_gguf_moe_impl,
                _q4s_ep4_gguf_moe_fake,
            ),
            (
                "q4s_ep4_gguf_moe_block_fused",
                "q4s_ep4_gguf_moe_block_fused(Tensor x, str block_key) -> Tensor",
                _q4s_ep4_gguf_moe_block_fused_impl,
                _q4s_ep4_gguf_moe_block_fused_fake,
            ),
            (
                "q4s_ep4_gguf_moe_block_pair",
                "q4s_ep4_gguf_moe_block_pair(Tensor x, str block_key) -> (Tensor, Tensor)",
                _q4s_ep4_gguf_moe_block_pair_impl,
                _q4s_ep4_gguf_moe_block_pair_fake,
            ),
            (
                "q4s_ep4_gguf_moe_block_prefill",
                "q4s_ep4_gguf_moe_block_prefill(Tensor x, str block_key) -> Tensor",
                _q4s_ep4_gguf_moe_block_prefill_impl,
                _q4s_ep4_gguf_moe_block_prefill_fake,
            ),
            (
                "q4s_ep4_gguf_partial",
                "q4s_ep4_gguf_partial(Tensor x, str block_key) -> Tensor",
                _q4s_ep4_gguf_partial_impl,
                _q4s_ep4_gguf_partial_fake,
            ),
        ]
    )


# ---------------------------------------------------------------------------
# Q4SEp4GgufExperts module
# ---------------------------------------------------------------------------


class Q4SEp4GgufExperts(nn.Module):
    """EP=4 GGUF (`Q8_0`/`Q6_K`) & VoltaQ68 (`VQ8`/`VQ6`) routed experts on Volta sm_70."""

    def __init__(
        self,
        num_experts: int = _Q4S_E,
        top_k: int = _Q4S_TOPK,
        hidden_size: int = _Q4S_H,
        intermediate_size: int = _Q4S_I,
        *,
        ep_rank: int | None = None,
        ep_size: int | None = None,
        prefix: str = "",
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        if ep_rank is None or ep_size is None:
            from vllm.distributed import (
                get_tensor_model_parallel_rank,
                get_tensor_model_parallel_world_size,
            )

            ep_rank = get_tensor_model_parallel_rank() if ep_rank is None else ep_rank
            ep_size = get_tensor_model_parallel_world_size() if ep_size is None else ep_size

        assert num_experts % ep_size == 0, f"num_experts={num_experts} % ep_size={ep_size} != 0"
        self.ep_rank = int(ep_rank)
        self.ep_size = int(ep_size)
        self.global_num_experts = int(num_experts)
        self.num_experts = int(num_experts // ep_size)
        self.local_num_experts = self.num_experts
        self.top_k = int(top_k)
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.expert_lo = self.ep_rank * self.num_experts
        self.expert_hi = self.expert_lo + self.num_experts
        self.layer_name = prefix

        self._target_device = torch.device(device) if device is not None else torch.empty(0).device

        self.is_internal_router = False
        self.runner = Ep4RunnerStub()
        self.expert_mapping: list[tuple[str, str, int, str]] = []
        self.quant_method = Ep4QuantMethod(Q4SEp4GgufExperts)
        self._hc_prefill_peer_consumer = True

        self.w13_qtype: int = 0
        self.w2_qtype: int = 0
        self._proj_types: dict[str, int] = {}
        self._vq_pending: dict[str, dict[str, torch.Tensor]] = {}

        self.w13_p0: nn.Parameter | None = None
        self.w13_p1: nn.Parameter | None = None
        self.w13_p2: nn.Parameter | None = None
        self.w13_d: nn.Parameter | None = None
        self.w2_p0: nn.Parameter | None = None
        self.w2_p1: nn.Parameter | None = None
        self.w2_p2: nn.Parameter | None = None
        self.w2_d: nn.Parameter | None = None

        self._postprocessed: bool = False
        self._experts_key = prefix or f"ep4_gguf_experts_{id(self)}"
        _EP4_GGUF_EXPERTS[self._experts_key] = self
        _ensure_custom_op()

    def update_expert_map(self) -> None:
        return

    def _alloc_planes(self, which: str, qtype: int) -> None:
        p0_attr = f"{which}_p0"
        qtype_attr = f"{which}_qtype"
        if getattr(self, p0_attr) is not None:
            cur_qt = getattr(self, qtype_attr)
            if cur_qt != qtype:
                raise ValueError(
                    f"Q4SEp4GgufExperts ({self.layer_name}): mixed {which} qtypes "
                    f"{cur_qt} vs {qtype}"
                )
            return
        if qtype not in _SUPPORTED_QTYPES:
            raise ValueError(
                f"Q4SEp4GgufExperts ({self.layer_name}): unsupported {which} qtype {qtype}"
            )
        setattr(self, qtype_attr, qtype)
        dev = self._target_device
        e_loc = self.num_experts
        if which == "w13":
            n_out, k_in = 2 * self.intermediate_size, self.hidden_size
        else:
            n_out, k_in = self.hidden_size, self.intermediate_size

        def _mk(cols: int, dtype: torch.dtype) -> nn.Parameter:
            return nn.Parameter(
                torch.empty((e_loc, n_out, cols), dtype=dtype, device=dev), requires_grad=False
            )

        if qtype == QTYPE_Q8_0:
            setattr(self, f"{which}_p0", _mk(k_in, torch.int8))
            setattr(self, f"{which}_d", _mk(k_in // 32, torch.float16))
        elif qtype == QTYPE_VQ8_G64:
            setattr(self, f"{which}_p0", _mk(k_in, torch.int8))
            setattr(self, f"{which}_d", _mk(k_in // 64, torch.float16))
        elif qtype == QTYPE_VQ6_G64:
            setattr(self, f"{which}_p0", _mk(k_in // 2, torch.uint8))
            setattr(self, f"{which}_p1", _mk(k_in // 4, torch.uint8))
            setattr(self, f"{which}_d", _mk((k_in // 64) * 2, torch.float16))
        else:
            setattr(self, f"{which}_p0", _mk(k_in // 2, torch.uint8))
            setattr(self, f"{which}_p1", _mk(k_in // 4, torch.uint8))
            setattr(self, f"{which}_p2", _mk(k_in // 16, torch.int8))
            setattr(self, f"{which}_d", _mk(k_in // 256, torch.float16))

    def _alloc_w13_planes(self, qtype: int) -> None:
        self._alloc_planes("w13", qtype)

    def _alloc_w2_planes(self, qtype: int) -> None:
        self._alloc_planes("w2", qtype)

    def _infer_qtype_from_shape(self, row_bytes: int, k_dim: int) -> int:
        if row_bytes == (k_dim // 32) * 34:
            return QTYPE_Q8_0
        if row_bytes == (k_dim // 256) * 210:
            return QTYPE_Q6_K
        raise ValueError(
            f"Q4SEp4GgufExperts ({self.layer_name}): cannot infer GGUF qtype for "
            f"K={k_dim}, row_bytes={row_bytes}"
        )

    def _stage_to_gpu(self, tensor: torch.Tensor) -> torch.Tensor:
        t_u8 = tensor.view(torch.uint8) if tensor.dtype != torch.uint8 else tensor
        if t_u8.is_cuda and t_u8.device == self._target_device and t_u8.is_contiguous():
            return t_u8
        t_c = t_u8 if t_u8.is_contiguous() else t_u8.contiguous()
        stage = _get_repack_stage(self._target_device, t_c.numel()).view(t_c.shape)
        stage.copy_(t_c, non_blocking=False)
        return stage

    def _repack_expert_slice(
        self,
        proj: str,
        le: int,
        raw_tensor: torch.Tensor,
        qtype: int,
    ) -> set[str]:
        raw_gpu = self._stage_to_gpu(raw_tensor)
        is_w13 = proj in ("gate_proj", "w1", "up_proj", "w3")
        which = "w13" if is_w13 else "w2"
        self._alloc_planes(which, qtype)
        p0 = getattr(self, f"{which}_p0")
        p1 = getattr(self, f"{which}_p1")
        p2 = getattr(self, f"{which}_p2")
        d = getattr(self, f"{which}_d")
        assert p0 is not None and d is not None

        if is_w13:
            inter = self.intermediate_size
            sl = slice(0, inter) if proj in ("gate_proj", "w1") else slice(inter, 2 * inter)
            idx = (le, sl)
        else:
            idx = le

        if qtype == QTYPE_Q8_0:
            repack_q8_0_raw_to_tiled(raw_gpu, p0.data[idx], d.data[idx])
            return {f"{which}_p0", f"{which}_d"}
        assert p1 is not None and p2 is not None
        repack_q6_k_raw_to_tiled(raw_gpu, p0.data[idx], p1.data[idx], p2.data[idx], d.data[idx])
        return {f"{which}_p0", f"{which}_p1", f"{which}_p2", f"{which}_d"}

    def _maybe_flush_vq_proj(self, proj: str) -> set[str]:
        bucket = self._vq_pending.get(proj)
        if not bucket:
            return set()
        which = "w13" if proj == "gate_up_proj" else "w2"
        dev = self._target_device
        if "vq_q8" in bucket and "vq_d" in bucket:
            q_cpu, d_cpu = bucket.pop("vq_q8"), bucket.pop("vq_d")
            self._vq_pending.pop(proj, None)
            self._alloc_planes(which, QTYPE_VQ8_G64)
            p0, d = getattr(self, f"{which}_p0"), getattr(self, f"{which}_d")
            assert p0 is not None and d is not None
            for le in range(self.num_experts):
                repack_vq8_split_to_tiled(
                    q_cpu[le].to(device=dev, non_blocking=False),
                    d_cpu[le].to(device=dev, non_blocking=False),
                    p0.data[le],
                    d.data[le],
                )
            return {f"{which}_p0", f"{which}_d"}
        if "vq_q4" in bucket and "vq_q2" in bucket and "vq_dm" in bucket:
            q4_cpu, q2_cpu, dm_cpu = bucket.pop("vq_q4"), bucket.pop("vq_q2"), bucket.pop("vq_dm")
            self._vq_pending.pop(proj, None)
            self._alloc_planes(which, QTYPE_VQ6_G64)
            p0 = getattr(self, f"{which}_p0")
            p1 = getattr(self, f"{which}_p1")
            d = getattr(self, f"{which}_d")
            assert p0 is not None and p1 is not None and d is not None
            for le in range(self.num_experts):
                repack_vq6_split_to_tiled(
                    q4_cpu[le].to(device=dev, non_blocking=False),
                    q2_cpu[le].to(device=dev, non_blocking=False),
                    dm_cpu[le].to(device=dev, non_blocking=False),
                    p0.data[le],
                    p1.data[le],
                    d.data[le],
                )
            return {f"{which}_p0", f"{which}_p1", f"{which}_d"}
        return set()

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Consume GGUF or VoltaQ68 tensors under `...mlp.experts.*`, skipping non-local experts."""
        loaded: set[str] = set()
        lo, hi = self.expert_lo, self.expert_hi

        for weight_name, tensor in weights:
            parts = weight_name.split(".")
            if len(parts) == 2 and parts[0] in ("gate_up_proj", "down_proj") and parts[1].startswith("vq_"):
                proj, suffix = parts[0], parts[1]
                self._vq_pending.setdefault(proj, {})[suffix] = tensor[lo:hi].contiguous()
                loaded.update(self._maybe_flush_vq_proj(proj))
                continue
            if len(parts) == 3 and parts[0].isdigit():
                e = int(parts[0])
                proj, suffix = parts[1], parts[2]
                if suffix == "qweight_type":
                    if proj not in self._proj_types:
                        self._proj_types[proj] = int(tensor.reshape(()).item())
                    continue
                if not (lo <= e < hi):
                    continue
                if suffix != "qweight":
                    raise ValueError(
                        f"Q4SEp4GgufExperts ({self.layer_name}): unexpected suffix {weight_name!r}"
                    )
                if proj in ("gate_proj", "w1", "up_proj", "w3"):
                    k_dim = self.hidden_size
                elif proj in ("down_proj", "w2"):
                    k_dim = self.intermediate_size
                else:
                    raise ValueError(
                        f"Q4SEp4GgufExperts ({self.layer_name}): unexpected projection {weight_name!r}"
                    )
                qtype = self._proj_types.get(proj)
                if qtype is None:
                    qtype = self._infer_qtype_from_shape(int(tensor.shape[1]), k_dim)
                    self._proj_types[proj] = qtype
                loaded.update(self._repack_expert_slice(proj, e - lo, tensor, qtype))
            else:
                raise ValueError(
                    f"Q4SEp4GgufExperts ({self.layer_name}): unexpected weight key {weight_name!r}"
                )

        return loaded

    def process_weights_after_loading(self) -> None:
        """Finalize split-plane weights, release repack staging, and preallocate CUDA-graph scratch."""
        if self._postprocessed:
            return
        self._postprocessed = True

        for which in ("w13", "w2"):
            if getattr(self, f"{which}_p0") is None:
                self._alloc_planes(which, QTYPE_Q8_0)
                getattr(self, f"{which}_p0").data.zero_()
                getattr(self, f"{which}_d").data.fill_(1e-3)

        dev = self.w13_d.device
        _free_repack_stage(dev)

        if dev.type == "cuda":
            load_ep4_route_ext()
            preallocate_ep4_route_scratch(dev)
            load_ep4_gguf_prefill_ext()
            preallocate_ep4_gguf_prefill_scratch(
                dev,
                h=self.hidden_size,
                inter=self.intermediate_size,
                e_local=self.num_experts,
                topk=self.top_k,
            )
            if is_ep4_gguf_fused_enabled() and _is_fused_device_supported(dev):
                load_ep4_gguf_fused_ext()
                preallocate_ep4_gguf_fused_scratch(dev)

    def forward(self, hidden_states: torch.Tensor, gate_weight: torch.Tensor) -> torch.Tensor:
        return torch.ops.vllm.q4s_ep4_gguf_moe(hidden_states, gate_weight, self._experts_key)


# ---------------------------------------------------------------------------
# Q8_0 shared_expert capture hook (instance-level, zero edits to vLLM)
# ---------------------------------------------------------------------------


def _capture_shared_q8_0(block: Any, proj: nn.Module, is_gate_up: bool) -> None:
    """Repack Q8_0 shared_expert weights onto `block` before GGUFLinearMethod discards `qweight`."""
    qweight = getattr(proj, "qweight", None)
    qweight_type = getattr(proj, "qweight_type", None)
    if qweight is None or qweight_type is None:
        return
    try:
        dc = getattr(qweight, "data_container", None)
        if dc:
            shard_ids = sorted(qweight.shard_id)
            types = [int(qweight_type.shard_weight_type[i]) for i in shard_ids]
            if not types or any(t != QTYPE_Q8_0 for t in types):
                return
            dev = qweight.device
            raw = torch.cat(
                [dc[qweight.shard_id_map[i]].to(device=dev) for i in shard_ids], dim=0
            ).contiguous()
        else:
            if int(getattr(qweight_type, "weight_type", -1)) != QTYPE_Q8_0:
                return
            raw = qweight.data.contiguous()
        if not (raw.is_cuda and raw.dtype == torch.uint8 and raw.ndim == 2):
            return
        expected = (
            (2 * _Q4S_SH_I, (_Q4S_H // 32) * 34)
            if is_gate_up
            else (_Q4S_H, (_Q4S_SH_I // 32) * 34)
        )
        if tuple(raw.shape) != expected:
            return
        q, d = repack_q8_0_raw_to_split(raw)
        if is_gate_up:
            block._q4s_sh_gu_q, block._q4s_sh_gu_d = q, d
        else:
            block._q4s_sh_dn_q, block._q4s_sh_dn_d = q, d
    except Exception as exc:
        log.debug("q4sfuse.ep4_moe_gguf: Q8_0 shared_expert capture skipped (%s)", exc)


def _attach_shared_q8_capture_hook(block: Any, proj: nn.Module | None, is_gate_up: bool) -> None:
    if proj is None:
        return
    qm = getattr(proj, "quant_method", None)
    if qm is None or not hasattr(qm, "process_weights_after_loading"):
        return
    orig_proc = qm.process_weights_after_loading

    def _wrapped_proc(layer: nn.Module) -> Any:
        try:
            from . import gguf_dense as _gd

            gd_on = _gd.gguf_dense_enabled()
        except Exception:
            gd_on = False
        if layer is proj and is_ep4_gguf_fuse_shared_enabled() and not gd_on:
            _capture_shared_q8_0(block, layer, is_gate_up)
        return orig_proc(layer)

    qm.process_weights_after_loading = _wrapped_proc


# ---------------------------------------------------------------------------
# Eligibility predicate & Qwen4ExpSparseMoeBlock hook
# ---------------------------------------------------------------------------


def _is_gguf_quant_config(quant_config: Any) -> bool:
    if quant_config is None:
        return False
    get_name = getattr(quant_config, "get_name", None)
    qname = str(get_name() if callable(get_name) else "").lower()
    return qname in ("gguf", "volta_q68")


def _should_activate_q4s_ep4_gguf(vllm_config: Any, prefix: str) -> bool:
    if not should_activate_q4s_ep4_common(vllm_config, prefix, enabled=is_ep4_gguf_enabled()):
        return False
    return _is_gguf_quant_config(getattr(vllm_config, "quant_config", None))


def install() -> None:
    """Install Q4S EP=4 GGUF MoE hook on `Qwen4ExpSparseMoeBlock` (idempotent, chains cleanly)."""
    global _INSTALLED
    if _INSTALLED or not is_ep4_gguf_enabled():
        return
    _INSTALLED = True

    syms = import_ep4_block_vllm_syms()
    if syms is None:
        log.debug("q4sfuse.ep4_moe_gguf: vllm Qwen4ExpSparseMoeBlock unavailable")
        return

    Qwen4ExpSparseMoeBlock = syms["Qwen4ExpSparseMoeBlock"]
    if getattr(Qwen4ExpSparseMoeBlock.__init__, "_q4s_ep4_gguf_wrapped", False):
        return

    _ensure_custom_op()
    orig_init = Qwen4ExpSparseMoeBlock.__init__
    orig_forward = Qwen4ExpSparseMoeBlock.forward
    orig_forward_partials = getattr(Qwen4ExpSparseMoeBlock, "forward_partials", None)
    tp_all_reduce = syms["tp_all_reduce"]
    activated_layers = [0]

    def _wrapped_init(
        self: Any,
        vllm_config: Any,
        prefix: str = "",
        reduce_results: bool = True,
    ) -> None:
        if not _should_activate_q4s_ep4_gguf(vllm_config, prefix):
            self._q4s_ep4_gguf_active = False
            try:
                orig_init(self, vllm_config=vllm_config, prefix=prefix, reduce_results=reduce_results)
            except TypeError:
                orig_init(self, vllm_config=vllm_config, prefix=prefix)
            return

        # Mirrors ep4_moe.py: set self._sm70_partial_output = not reduce_results in shared init.
        config, tp_rank = init_ep4_moe_block_common(self, vllm_config, prefix, reduce_results, syms)
        self._sm70_partial_output = not reduce_results
        self._q4s_sh_gu_q = None
        self._q4s_sh_gu_d = None
        self._q4s_sh_dn_q = None
        self._q4s_sh_dn_d = None
        if self.shared_expert is not None:
            _attach_shared_q8_capture_hook(
                self, getattr(self.shared_expert, "gate_up_proj", None), is_gate_up=True
            )
            _attach_shared_q8_capture_hook(
                self, getattr(self.shared_expert, "down_proj", None), is_gate_up=False
            )

        self.experts = Q4SEp4GgufExperts(
            num_experts=config.num_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            ep_rank=tp_rank,
            ep_size=self.tp_size,
            prefix=f"{prefix}.experts",
        )
        self._q4s_ep4_active = False
        self._q4s_ep4_gguf_active = True
        self._ep4_gguf_block_key = prefix or f"gguf_layer{self.layer_idx}"
        _EP4_GGUF_BLOCKS[self._ep4_gguf_block_key] = self
        activated_layers[0] += 1
        if activated_layers[0] == 1:
            log.info(
                "q4sfuse.ep4_moe_gguf: activated Hybrid TP4-Attn + EP4-MoE GGUF (Q8_0/Q6_K) on Q4S "
                "(E=256->64/rank, H=2048, I=512 full-width, top_k=8, fused_m8=%s, fuse_shared=%s, "
                "overlap_shared=%s[smem=%d])",
                is_ep4_gguf_fused_enabled(),
                is_ep4_gguf_fuse_shared_enabled(),
                is_ep4_overlap_shared_enabled(),
                ep4_shared_smem_bytes(),
            )

    def _wrapped_forward(
        self: Any,
        hidden_states: torch.Tensor,
        already_sequence_parallel: bool = False,
    ) -> torch.Tensor:
        if not getattr(self, "_q4s_ep4_gguf_active", False):
            try:
                return orig_forward(self, hidden_states, already_sequence_parallel)
            except TypeError:
                return orig_forward(self, hidden_states)

        orig_shape = hidden_states.shape
        x = hidden_states.view(-1, orig_shape[-1])
        if not torch.compiler.is_compiling():
            wait_hc_ag_peers_if_needed(x)
        if getattr(self, "_sm70_partial_output", False):
            return torch.ops.vllm.q4s_ep4_gguf_partial(x, self._ep4_gguf_block_key).view(orig_shape)
        routed_partial = self.experts(x, self.gate.weight)
        combined_partial = (
            routed_partial + self.shared_expert(x)
            if self.shared_expert is not None
            else routed_partial
        )
        return tp_all_reduce(combined_partial).view(orig_shape)

    def _wrapped_forward_partials(
        self: Any,
        hidden_states: torch.Tensor,
        *,
        hc_sequence_parallel: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if not getattr(self, "_q4s_ep4_gguf_active", False):
            assert orig_forward_partials is not None
            if hc_sequence_parallel:
                return orig_forward_partials(self, hidden_states, hc_sequence_parallel=True)
            return orig_forward_partials(self, hidden_states)
        x = hidden_states.view(-1, hidden_states.shape[-1])
        if not hc_sequence_parallel and use_sm70_decode_graph():
            if self.shared_expert is not None and _extract_fused_shared_weights(self) is None:
                return torch.ops.vllm.q4s_ep4_gguf_moe_block_pair(x, self._ep4_gguf_block_key)
            return torch.ops.vllm.q4s_ep4_gguf_moe_block_fused(x, self._ep4_gguf_block_key), None
        return torch.ops.vllm.q4s_ep4_gguf_moe_block_prefill(x, self._ep4_gguf_block_key), None

    _wrapped_init._q4s_ep4_gguf_wrapped = True  # type: ignore[attr-defined]
    Qwen4ExpSparseMoeBlock.__init__ = _wrapped_init  # type: ignore[method-assign]
    Qwen4ExpSparseMoeBlock.forward = _wrapped_forward  # type: ignore[method-assign]
    if orig_forward_partials is not None:
        Qwen4ExpSparseMoeBlock.forward_partials = _wrapped_forward_partials  # type: ignore[method-assign]
