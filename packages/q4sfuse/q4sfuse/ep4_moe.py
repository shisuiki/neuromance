# SPDX-License-Identifier: Apache-2.0
"""Volta (sm_70) Hybrid TP4-Attention + EP4-MoE NVFP4 engine for Qwen4-35B-A3B-NVFP4 (Q4S).

Replaces default TP4 skinny (`I_local=128`, 256 replicated experts) NVFP4 MoE on
Q4S layers 0..39 with exact native EP4 (`E_local=64` local experts per TP rank at FULL width
`I=512`, `H=2048`, `top_k=8`, stacked `[gate_0..511, up_0..511]`):

  - **M <= 8** (`csrc/q4s_ep4_moe_fused.cu`): 1-launch persistent 80-CTA x 1024-thread kernel
    fusing router GEMV + exact FP32 softmax top-8 renormalize + EP4 local filter + stacked
    W13/SwiGLU + W2 + slot-order token sum (zero host sync, zero memset, zero register spills,
    100% CUDA-graph safe).
  - **M = 9..64 & prefill M = 65..4096** (`csrc/q4s_ep4_route.cu` + `csrc/q4s_ep4_prefill.cu`):
    cuBLAS FP32 router logits -> fused zero-sync softmax top-8 EP4 bucket sort -> exact native
    Volta HMMA.884 NVFP4 MoE (`BM=8/16/32/64`, stacked `[gate, up]` fused FP32 SwiGLU, zero
    `y13` HBM buffer, zero host sync, 100% CUDA-graph safe), plus SM70 skinny prefill +
    direct-to-RS-IPC for large prefill batches (`M >= 448`).
  - **Single AllReduce composition**: computes `local_routed + shared_expert(x)` followed by ONE
    `tensor_model_parallel_all_reduce` (zero extra All-to-Alls).
  - **MTP isolation**: strictly activates only on NVFP4 MoE layers (`layers.0..39.mlp` with
    `E=256, H=2048, I=512, top_k=8, tp_size=4`); leaves layer 40 / MTP BF16 MoE untouched.

Opt out with `Q4S_EP4=0` (default ON when `tp_size == 4` on SM70).
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from types import ModuleType
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from ._ep4_common import (
    MAX_FUSED_TOKENS,
    Q4S_E as _Q4S_E,
    Q4S_E_LOCAL as _Q4S_E_LOCAL,
    Q4S_H as _Q4S_H,
    Q4S_I as _Q4S_I,
    Q4S_N13 as _Q4S_N13,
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
    select_and_route_ep4_common,
    should_activate_q4s_ep4_common,
    try_acquire_rs_ipc_view,
    use_sm70_decode_graph,
)
from ._utils import env_bool, get_logger, wait_hc_ag_peers_if_needed

log = get_logger("ep4_moe")

# ---------------------------------------------------------------------------
# Constants & global state
# ---------------------------------------------------------------------------

_Q4S_GROUP_SIZE = 16
_EXT_FUSED_NAME = "q4s_ep4_moe_fused"
_EXT_PREFILL_NAME = "q4s_ep4_prefill"

# Per-device persistent scratch buffers (zero allocs during CUDA graph capture):
_FUSED_SCRATCH: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_ROUTE_SCRATCH: dict[int, dict[str, torch.Tensor]] = {}
_PREFILL_SCRATCH: dict[int, dict[str, torch.Tensor]] = {}
_SKINNY_TOPK_SCRATCH: dict[int, dict[str, Any]] = {}
_EP4_BLOCKS: dict[str, Any] = {}
_PREFILL_HOT_DEPS: dict[str, Any] | None = None
_LOGGED_SKINNY_RS_IPC = False

_INSTALLED = False
_CUSTOM_OP_REGISTERED = False


def is_ep4_enabled() -> bool:
    return env_bool("Q4S_EP4", True)


def is_ep4_moe_fused_enabled() -> bool:
    return env_bool("Q4S_EP4_FUSED", True)


def is_ep4_skinny_prefill_enabled() -> bool:
    return env_bool("Q4S_EP4_SKINNY_PREFILL", True)


def _prealloc_tokens() -> int:
    return max(64, int(os.environ.get("Q4S_EP4_PREALLOC_TOKENS", "1024")))


def _chunk_cap() -> int:
    return max(256, int(os.environ.get("Q4S_EP4_CHUNK_CAP", "2048")))


# ---------------------------------------------------------------------------
# CUDA extension loaders
# ---------------------------------------------------------------------------


def load_ep4_moe_fused_ext(verbose: bool = False, force_rebuild: bool = False) -> ModuleType:
    return load_ep4_ext(
        _EXT_FUSED_NAME, "q4s_ep4_moe_fused.cu", verbose=verbose, force_rebuild=force_rebuild
    )


def load_ep4_prefill_ext(verbose: bool = False, force_rebuild: bool = False) -> ModuleType:
    return load_ep4_ext(
        _EXT_PREFILL_NAME,
        "q4s_ep4_prefill.cu",
        watch_headers=("q4s_ep4_prefill_common.cuh",),
        verbose=verbose,
        force_rebuild=force_rebuild,
    )


# ---------------------------------------------------------------------------
# QPN prepacking & per-device scratch management
# ---------------------------------------------------------------------------


def _as_u8(t: torch.Tensor) -> torch.Tensor:
    if t.dtype != torch.uint8:
        t = t.view(torch.uint8)
    return t.contiguous()


def _qpn_prepack(
    codes: torch.Tensor, scales: torch.Tensor, scale_group: int = 16
) -> tuple[torch.Tensor, torch.Tensor]:
    """Permute one weight matrix into Volta mma.m8n8k4 QPN fragment order."""
    try:
        from vllm.model_executor.layers.fused_moe.experts.skinny_sm70_moe import qpn_prepack

        return qpn_prepack(codes, scales, scale_group)
    except Exception:
        pass

    n, k2 = codes.shape
    k = k2 * 2
    if n % 32 or k % 64 or k % scale_group:
        raise ValueError(f"QPN prepack needs N % 32 == 0 and K % 64 == 0, got N={n} K={k}")
    dev = codes.device
    tiles, groups = n // 32, k // scale_group
    lane = torch.arange(32, device=dev)
    col = ((lane >> 2) & 3) * 8 + (lane & 3) + ((lane & 16) > 0).long() * 4
    korder = torch.tensor(
        [0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15], device=dev
    )
    nib = torch.stack([codes & 0xF, codes >> 4], dim=-1).view(n, k)
    cgroups = k // 16
    g = torch.arange(groups, device=dev)
    cg = torch.arange(cgroups, device=dev)
    kidx = cg.view(cgroups, 1) * 16 + korder.view(1, 16)
    qc = torch.empty(tiles, cgroups, 32, 8, dtype=torch.uint8, device=dev)
    qs = torch.empty(tiles, groups, 32, dtype=torch.uint8, device=dev)
    chunk = max(1, 36864 // max(groups, cgroups))
    for t0 in range(0, tiles, chunk):
        t1 = min(t0 + chunk, tiles)
        tt = t1 - t0
        ncol = torch.arange(t0, t1, device=dev).view(tt, 1) * 32 + col.view(1, 32)
        nb = nib[
            ncol.view(tt, 1, 32, 1).expand(tt, cgroups, 32, 16),
            kidx.view(1, cgroups, 1, 16).expand(tt, cgroups, 32, 16),
        ]
        qc[t0:t1] = nb[..., 0::2] | (nb[..., 1::2] << 4)
        qs[t0:t1] = scales[
            ncol.view(tt, 1, 32).expand(tt, groups, 32),
            g.view(1, groups, 1).expand(tt, groups, 32),
        ]
    return qc.view(-1).contiguous(), qs.view(-1).contiguous()


def _get_fused_scratch(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return get_fused_scratch(
        _FUSED_SCRATCH,
        device,
        label="q4s_ep4_moe_fused",
        prealloc_hint="preallocate_ep4_moe_fused_scratch",
    )


def preallocate_ep4_moe_fused_scratch(device: torch.device | str | int | None = None) -> None:
    dev, idx = _device_index(device)
    _get_fused_scratch(dev)
    if _is_fused_device_supported(dev):
        load_ep4_moe_fused_ext().init_q4s_ep4_moe_fused(idx)


def _get_route_scratch(
    device: torch.device, min_slots: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return get_route_scratch(
        _ROUTE_SCRATCH,
        device,
        min_slots,
        prealloc_tokens=_prealloc_tokens(),
        env_var="Q4S_EP4_PREALLOC_TOKENS",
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
        label="q4s_ep4_prefill",
        prealloc_hint="preallocate_ep4_prefill_scratch",
        env_var="Q4S_EP4_PREALLOC_TOKENS",
        inv_perm_in_mode5=False,
    )


def preallocate_ep4_prefill_scratch(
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


def ep4_moe_fused_kernel_info(device: torch.device | str | int | None = None) -> dict[str, int]:
    """Return kernel register count, static/dynamic SMEM bytes, local spill bytes, and occupancy."""
    _, idx = _device_index(device)
    ext = load_ep4_moe_fused_ext()
    regs, static_smem, local_bytes, max_dyn, occ, req_dyn, max_routes = (
        ext.q4s_ep4_moe_fused_kernel_info(idx)
    )
    return {
        "num_regs": int(regs),
        "static_smem_bytes": int(static_smem),
        "local_bytes": int(local_bytes),
        "max_dyn_smem_bytes": int(max_dyn),
        "occupancy": int(occ),
        "req_dyn_smem_bytes": int(req_dyn),
        "max_stage_routes": int(max_routes),
    }


def is_ep4_moe_fused_eligible(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    w13_qpn: torch.Tensor,
    w2_qpn: torch.Tensor,
    expert_lo: int,
    expert_hi: int,
) -> bool:
    if not is_ep4_moe_fused_enabled():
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
    e_local = int(expert_hi - expert_lo)
    return (
        gate_weight.dtype == torch.float16
        and tuple(gate_weight.shape) == (_Q4S_E, _Q4S_H)
        and 1 <= e_local <= _Q4S_E_LOCAL
        and tuple(w13_qpn.shape) == (e_local, _Q4S_N13, _Q4S_H // 2)
        and tuple(w2_qpn.shape) == (e_local, _Q4S_H, _Q4S_I // 2)
        and expert_lo >= 0
        and expert_hi <= _Q4S_E
    )


def ep4_nvfp4_moe_fused_cuda(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    w13_qpn: torch.Tensor,
    s13_qpn: torch.Tensor,
    g13_t: torch.Tensor,
    w2_qpn: torch.Tensor,
    s2_qpn: torch.Tensor,
    g2_t: torch.Tensor,
    expert_lo: int,
    expert_hi: int,
    is_padding: torch.Tensor | None = None,
    *,
    sh_gu_w: torch.Tensor | None = None,
    sh_dn_w: torch.Tensor | None = None,
    sh_gt_w: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run 1-launch persistent Volta sm_70 Q4S EP=4 NVFP4 MoE (+ optional fused shared_expert) for `M <= 8`."""
    m = int(x.shape[0])
    if out is None:
        out = torch.empty((m, _Q4S_H), dtype=torch.float16, device=x.device)
    if m == 0:
        return out

    ext = load_ep4_moe_fused_ext()
    logits, act, counters = _get_fused_scratch(x.device)
    pad = is_padding.contiguous() if is_padding is not None else None

    ext.ep4_nvfp4_moe_fused_sm70(
        x.contiguous(),
        gate_weight.contiguous(),
        pad,
        _as_u8(w13_qpn),
        _as_u8(s13_qpn),
        g13_t.contiguous(),
        _as_u8(w2_qpn),
        _as_u8(s2_qpn),
        g2_t.contiguous(),
        sh_gu_w.contiguous() if sh_gu_w is not None else None,
        sh_dn_w.contiguous() if sh_dn_w is not None else None,
        sh_gt_w.contiguous() if sh_gt_w is not None else None,
        logits,
        act,
        counters,
        out,
        int(expert_lo),
        int(expert_hi),
    )
    return out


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
    """Fused FP32 softmax + top-k + renormalize + zero-sync EP=4 bucket sort."""
    return select_and_route_ep4_common(
        logits,
        expert_lo,
        expert_hi,
        topk,
        is_padding,
        return_local_counts=return_local_counts,
        small_m_max=16,
        get_route_scratch_fn=_get_route_scratch,
    )


def nvfp4_qpn_dequant_expert(
    w_qpn: torch.Tensor,
    s_qpn: torch.Tensor,
    g_t: torch.Tensor,
    expert_idx: int,
    out: torch.Tensor | None = None,
    *,
    use_direct: bool = False,
) -> torch.Tensor:
    """Bit-exact dequantization of one QPN-prepacked NVFP4 expert -> `[N, K]` FP16."""
    ext = load_ep4_prefill_ext()
    n, k = int(w_qpn.shape[1]), int(w_qpn.shape[2]) * 2
    if out is None:
        out = torch.empty((n, k), dtype=torch.float16, device=w_qpn.device)
    ext.q4s_nvfp4_qpn_dequant_expert(
        _as_u8(w_qpn),
        _as_u8(s_qpn),
        g_t.contiguous(),
        int(expert_idx),
        out,
        bool(use_direct),
    )
    return out


def run_nvfp4_experts_prefill_cuda(
    x: torch.Tensor,
    w13_qpn: torch.Tensor,
    s13_qpn: torch.Tensor,
    g13_t: torch.Tensor,
    w2_qpn: torch.Tensor,
    s2_qpn: torch.Tensor,
    g2_t: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    *,
    precomputed_route: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    combine: bool = True,
    mode: int | None = None,
    use_direct_dequant: bool = False,
    shared_out: torch.Tensor | None = None,
    shared_ready_event: int = 0,
) -> torch.Tensor:
    """Exact native Volta sm_70 HMMA.884 Q4S EP=4 NVFP4 MoE for `M = 1..4096`."""
    ext = load_ep4_prefill_ext()
    num_tokens, hidden = int(x.shape[0]), int(x.shape[1])
    topk = int(ids.shape[1])
    num_local = int(g2_t.numel())
    n13 = int(w13_qpn.shape[1])
    inter = n13 // 2

    out_shape = (num_tokens, hidden) if combine else (num_tokens * topk, hidden)
    out = torch.empty(out_shape, dtype=torch.float16, device=x.device)
    if num_tokens == 0:
        return out

    exec_mode = 0 if mode is None else int(mode)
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
        ext.q4s_nvfp4_route_from_ids(
            ids.contiguous(), perm, gids, goff, counts, base, rank_buf, num_local
        )

    sh_c = (
        (shared_out if shared_out.is_contiguous() else shared_out.contiguous())
        if (combine and shared_out is not None)
        else None
    )
    fwd_args = (
        x.contiguous(),
        _as_u8(w13_qpn),
        _as_u8(s13_qpn),
        g13_t.contiguous(),
        _as_u8(w2_qpn),
        _as_u8(s2_qpn),
        g2_t.contiguous(),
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
        topk,
        bool(combine),
        exec_mode,
        bool(use_direct_dequant),
        sh_c,
    )
    if shared_ready_event:
        ext.q4s_ep4_prefill_moe_forward(*fwd_args, int(shared_ready_event))
    else:
        ext.q4s_ep4_prefill_moe_forward(*fwd_args)
    return out


# ---------------------------------------------------------------------------
# TorchDynamo-safe custom ops
# ---------------------------------------------------------------------------


def _run_q4s_ep4_chunk(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    w13_qpn: torch.Tensor,
    s13_qpn: torch.Tensor,
    g13_t: torch.Tensor,
    w2_qpn: torch.Tensor,
    s2_qpn: torch.Tensor,
    g2_t: torch.Tensor,
    expert_lo: int,
    expert_hi: int,
    is_padding: torch.Tensor | None,
    shared_out: torch.Tensor | None = None,
    shared_ready_event: int = 0,
) -> torch.Tensor:
    if shared_out is None and is_ep4_moe_fused_eligible(
        x, gate_weight, w13_qpn, w2_qpn, expert_lo, expert_hi
    ):
        return ep4_nvfp4_moe_fused_cuda(
            x,
            gate_weight,
            w13_qpn,
            s13_qpn,
            g13_t,
            w2_qpn,
            s2_qpn,
            g2_t,
            expert_lo,
            expert_hi,
            is_padding=is_padding,
        )
    if x.dtype == gate_weight.dtype == torch.float16:
        logits = torch.mm(x, gate_weight.t(), out_dtype=torch.float32)
    else:
        logits = torch.mm(x.float(), gate_weight.float().t())
    ids, route_weights, _src2dst, perm, gids, goff, _lc = select_and_route_ep4_cuda(
        logits,
        expert_lo,
        expert_hi,
        topk=_Q4S_TOPK,
        is_padding=is_padding,
        return_local_counts=False,
    )
    return run_nvfp4_experts_prefill_cuda(
        x,
        w13_qpn,
        s13_qpn,
        g13_t,
        w2_qpn,
        s2_qpn,
        g2_t,
        ids,
        route_weights,
        precomputed_route=(perm, gids, goff),
        combine=True,
        shared_out=shared_out,
        shared_ready_event=shared_ready_event,
    )


def _q4s_ep4_nvfp4_moe_impl(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    w13_qpn: torch.Tensor,
    s13_qpn: torch.Tensor,
    g13_t: torch.Tensor,
    w2_qpn: torch.Tensor,
    s2_qpn: torch.Tensor,
    g2_t: torch.Tensor,
    expert_lo: int,
    expert_hi: int,
) -> torch.Tensor:
    x = x.contiguous()
    num_tokens = int(x.shape[0])
    if num_tokens == 0:
        return x.new_empty(x.shape)

    is_padding = current_is_padding()
    cap = _chunk_cap()
    if num_tokens <= cap:
        return _run_q4s_ep4_chunk(
            x,
            gate_weight,
            w13_qpn,
            s13_qpn,
            g13_t,
            w2_qpn,
            s2_qpn,
            g2_t,
            expert_lo,
            expert_hi,
            is_padding,
        )

    out = torch.empty_like(x)
    for t0 in range(0, num_tokens, cap):
        t1 = min(t0 + cap, num_tokens)
        pad_c = None if is_padding is None else is_padding[t0:t1]
        out[t0:t1] = _run_q4s_ep4_chunk(
            x[t0:t1].contiguous(),
            gate_weight,
            w13_qpn,
            s13_qpn,
            g13_t,
            w2_qpn,
            s2_qpn,
            g2_t,
            expert_lo,
            expert_hi,
            pad_c,
        )
    return out


def _q4s_ep4_nvfp4_moe_fake(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    w13_qpn: torch.Tensor,
    s13_qpn: torch.Tensor,
    g13_t: torch.Tensor,
    w2_qpn: torch.Tensor,
    s2_qpn: torch.Tensor,
    g2_t: torch.Tensor,
    expert_lo: int,
    expert_hi: int,
) -> torch.Tensor:
    del gate_weight, w13_qpn, s13_qpn, g13_t, w2_qpn, s2_qpn, g2_t, expert_lo, expert_hi
    return x.new_empty(x.shape)


def _extract_fused_shared_weights(
    block: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Return `(sh_gu_w [256, 2048], sh_dn_w [2048, 128], sh_gt_w [1, 2048])` if FP16 fusable."""
    if not env_bool("Q4S_EP4_FUSE_SHARED", True):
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
    gu_w = getattr(gu_proj, "weight", None)
    dn_w = getattr(dn_proj, "weight", None)
    gt_w = getattr(gt, "weight", None)
    if not (
        isinstance(gu_w, torch.Tensor)
        and isinstance(dn_w, torch.Tensor)
        and isinstance(gt_w, torch.Tensor)
        and gu_w.is_cuda
        and gu_w.dtype == dn_w.dtype == gt_w.dtype == torch.float16
        and tuple(gu_w.shape) == (256, _Q4S_H)
        and tuple(dn_w.shape) == (_Q4S_H, 128)
        and tuple(gt_w.shape) == (1, _Q4S_H)
    ):
        return None
    return gu_w, dn_w, gt_w


def _run_ep4_block_combined_partial(
    block: Any,
    x_c: torch.Tensor,
    *,
    deps: dict[str, Any] | None = None,
) -> tuple[torch.Tensor, bool]:
    """Compute unreduced local EP4 + shared_expert partial; returns `(tensor, was_fused_m8)`."""
    m = int(x_c.shape[0])
    experts = block.experts
    sh_weights = _extract_fused_shared_weights(block)
    if sh_weights is not None and is_ep4_moe_fused_eligible(
        x_c,
        block.gate.weight,
        experts.w13_weight,
        experts.w2_weight,
        experts.expert_lo,
        experts.expert_hi,
    ):
        sh_gu_w, sh_dn_w, sh_gt_w = sh_weights
        return (
            ep4_nvfp4_moe_fused_cuda(
                x_c,
                block.gate.weight,
                experts.w13_weight,
                experts.w13_weight_scale,
                experts.w13_weight_scale_2,
                experts.w2_weight,
                experts.w2_weight_scale,
                experts.w2_weight_scale_2,
                experts.expert_lo,
                experts.expert_hi,
                is_padding=current_is_padding(deps),
                sh_gu_w=sh_gu_w,
                sh_dn_w=sh_dn_w,
                sh_gt_w=sh_gt_w,
            ),
            True,
        )

    cap = deps["chunk_cap"] if deps is not None else _chunk_cap()
    if block.shared_expert is not None and MAX_FUSED_TOKENS < m <= cap and x_c.dtype == torch.float16:
        sh_out, sh_ev = run_shared_expert_overlapped(block, x_c, m=m, use_q8_smem=False)
        return (
            _run_q4s_ep4_chunk(
                x_c,
                block.gate.weight,
                experts.w13_weight,
                experts.w13_weight_scale,
                experts.w13_weight_scale_2,
                experts.w2_weight,
                experts.w2_weight_scale,
                experts.w2_weight_scale_2,
                experts.expert_lo,
                experts.expert_hi,
                current_is_padding(deps),
                shared_out=sh_out,
                shared_ready_event=sh_ev,
            ),
            False,
        )

    routed_partial = experts(x_c, block.gate.weight)
    combined = (
        routed_partial + block.shared_expert(x_c)
        if block.shared_expert is not None
        else routed_partial
    )
    return combined, False


def _q4s_ep4_moe_block_fused_impl(x: torch.Tensor, block_key: str) -> torch.Tensor:
    """Dynamo-opaque decode EP4 MoE + shared_expert single-tensor partial for LL HCX combine."""
    block = _EP4_BLOCKS[block_key]
    x_c = x if x.is_contiguous() else x.contiguous()
    m = int(x_c.shape[0])
    if m == 0:
        return x_c.new_empty(x_c.shape)

    combined, fused_m8 = _run_ep4_block_combined_partial(block, x_c)
    if fused_m8:
        return combined
    return maybe_all_reduce_partial(combined, m, _get_prefill_hot_deps())


def _q4s_ep4_moe_block_fused_fake(x: torch.Tensor, block_key: str) -> torch.Tensor:
    del block_key
    return torch.empty_like(x)


def _q4s_ep4_moe_block_pair_impl(
    x: torch.Tensor, block_key: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dynamo-opaque decode EP4 MoE + shared_expert partial pair for LL HCX combine."""
    block = _EP4_BLOCKS[block_key]
    return block.experts(x, block.gate.weight), block.shared_expert(x)


def _q4s_ep4_moe_block_pair_fake(
    x: torch.Tensor, block_key: str
) -> tuple[torch.Tensor, torch.Tensor]:
    del block_key
    return torch.empty_like(x), torch.empty_like(x)


def _get_prefill_hot_deps() -> dict[str, Any]:
    global _PREFILL_HOT_DEPS
    if _PREFILL_HOT_DEPS is None:
        base = get_ep4_hot_deps()
        _PREFILL_HOT_DEPS = {
            **base,
            "skinny_enabled": is_ep4_skinny_prefill_enabled(),
            "skinny_min_m": int(os.environ.get("Q4S_EP4_SKINNY_PREFILL_MIN_M", "448")),
            "chunk_cap": _chunk_cap(),
        }
    return _PREFILL_HOT_DEPS


def _get_skinny_topk_scratch(
    dev: torch.device, rows: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Persistent per-device (tw, tids, tei, neg_one_i32) buffers to avoid 120 allocs/step."""
    dev_idx = dev.index if dev.index is not None else 0
    ws = _SKINNY_TOPK_SCRATCH.get(dev_idx)
    if ws is None or ws["cap"] < rows:
        cap = max(rows, 2048)
        ws = {
            "cap": cap,
            "tw": torch.empty((cap, _Q4S_TOPK), dtype=torch.float32, device=dev),
            "tids": torch.empty((cap, _Q4S_TOPK), dtype=torch.int32, device=dev),
            "tei": torch.empty((cap, _Q4S_TOPK), dtype=torch.int32, device=dev),
            "neg1": torch.tensor(-1, dtype=torch.int32, device=dev),
        }
        _SKINNY_TOPK_SCRATCH[dev_idx] = ws
    return ws["tw"][:rows], ws["tids"][:rows], ws["tei"][:rows], ws["neg1"]


def _get_experts_skinny_views(experts: Any) -> tuple[Any, ...]:
    views = getattr(experts, "_q4s_skinny_views", None)
    if views is None:
        views = (
            _as_u8(experts.w13_weight),
            _as_u8(experts.w13_weight_scale),
            experts.w13_weight_scale_2.contiguous(),
            _as_u8(experts.w2_weight),
            _as_u8(experts.w2_weight_scale),
            experts.w2_weight_scale_2.contiguous(),
            int(experts.num_experts),
            int(experts.expert_lo),
            int(experts.expert_hi),
            bool(getattr(experts, "_hc_prefill_peer_consumer", False)),
        )
        experts._q4s_skinny_views = views
    return views


def _run_ep4_skinny_prefill_block(
    x: torch.Tensor,
    block: Any,
    *,
    allow_rs_ipc: bool,
    deps: dict[str, Any] | None = None,
) -> tuple[torch.Tensor, bool] | None:
    """Fast SM70 prefill EP4 MoE via `skinny_moe_qpn_prefill_sm70` + direct-to-RS-IPC."""
    global _LOGGED_SKINNY_RS_IPC
    d = _get_prefill_hot_deps() if deps is None else deps
    rows = int(x.shape[0])
    if (
        not d["skinny_enabled"]
        or rows < d["skinny_min_m"]
        or x.dtype != torch.float16
        or x.ndim != 2
        or int(x.shape[1]) != _Q4S_H
        or not d["has_skinny_op"]
        or torch.cuda.is_current_stream_capturing()
    ):
        return None

    ops = d["ops"]
    chunk_max = d["skinny_max_chunk"]
    get_skinny_ws = d["get_skinny_ws"]
    wait_hc_ag = d["wait_hc_ag"]

    x_c = x if x.is_contiguous() else x.contiguous()
    dev = x_c.device

    # 1. Run shared_expert FIRST without waiting for HC AG peers so `_fn_shared_expert_prefill`
    #    overlaps its local-row GEMM with NVLink AG and defers sigmoid gate into W2 epilogue.
    sh, pending_gl = run_shared_expert_deferred_gate(
        block.shared_expert, x_c, d["pop_pending_gl"]
    )

    # 2. Ensure HC AG peers are ready, then compute FP32 softmax + top-8 + EP4 local mask.
    if wait_hc_ag is not None:
        wait_hc_ag(x_c)

    logits = F.linear(x_c, block.gate.weight)
    tw, tids, tei, neg1 = _get_skinny_topk_scratch(dev, rows)
    ops.topk_softmax(tw, tids, tei, logits, renormalize=True)

    w1_u8, s1_u8, g1_t, w2_u8, s2_u8, g2_t, e_local, lo, _hi, is_peer_consumer = (
        _get_experts_skinny_views(block.experts)
    )
    tids_local = tids - lo
    local_ids = torch.where((tids_local >= 0) & (tids_local < e_local), tids_local, neg1)
    is_padding = current_is_padding(d)
    if is_padding is not None and int(is_padding.shape[0]) >= rows:
        local_ids = torch.where(is_padding[:rows].unsqueeze(1), neg1, local_ids)

    skinny_op = torch.ops._C.skinny_moe_qpn_prefill_sm70

    def _run_chunks(dst: torch.Tensor, padded_end: int, scale_0125: bool) -> None:
        for start in range(0, rows, chunk_max):
            end = min(start + chunk_max, rows)
            n_c = end - start
            out_end = padded_end if end == rows else end
            ws = get_skinny_ws(dev, n_c, n_c * _Q4S_TOPK, e_local, _Q4S_I, _Q4S_H)
            ws_act = ws["act_flat"][: n_c * _Q4S_TOPK * _Q4S_I].view(n_c * _Q4S_TOPK, _Q4S_I)
            skinny_op(
                dst[start:out_end],
                x_c[start:end],
                local_ids[start:end],
                tw[start:end],
                w1_u8,
                s1_u8,
                g1_t,
                w2_u8,
                s2_u8,
                g2_t,
                ws["counts"],
                ws["offsets"],
                ws["cursors"],
                ws["sorted_tok"],
                ws["sorted_wt"],
                ws["tile_exp"],
                ws["tile_start"],
                ws["tile_count"],
                ws["num_tiles"],
                ws_act,
                ws["accum_f32"],
                0,
                sh[start:end] if sh is not None else None,
                pending_gl[start:end] if pending_gl is not None else None,
                bool(scale_0125),
            )

    # 3. Case A: TP4 HC sequence-parallel direct-to-RS-IPC zero-copy prestaging!
    rs_acq = try_acquire_rs_ipc_view(rows, is_peer_consumer, d) if allow_rs_ipc else None
    if rs_acq is not None:
        owner, ipc_view, padded_rows = rs_acq
        _run_chunks(ipc_view, padded_rows, scale_0125=True)
        out = finalize_rs_ipc_view(owner, ipc_view, rows)
        if not _LOGGED_SKINNY_RS_IPC:
            _LOGGED_SKINNY_RS_IPC = True
            log.info(
                "q4sfuse.ep4_moe: SM70 EP4 skinny prefill MoE direct-to-RS-IPC "
                "(E_local=64, I=512, fused shared*sigmoid(gate)+routed*0.125f) enabled."
            )
        return out, True

    # 4. Case B: Standard prefill buffer with fused shared*sigmoid(gate)+routed in W2 epilogue.
    out = torch.empty((rows, _Q4S_H), dtype=torch.float16, device=dev)
    _run_chunks(out, rows, scale_0125=False)
    return out, False


def _q4s_ep4_moe_block_prefill_impl(x: torch.Tensor, block_key: str) -> torch.Tensor:
    """Dynamo-opaque prefill/general EP4 MoE + shared_expert partial for HCX/SP lanes."""
    d = _get_prefill_hot_deps()
    block = _EP4_BLOCKS[block_key]
    fast = _run_ep4_skinny_prefill_block(x, block, allow_rs_ipc=True, deps=d)
    if fast is not None:
        out, prestaged = fast
        return maybe_all_reduce_partial(out, int(out.shape[0]), d, prestaged=prestaged)

    if d["wait_hc_ag"] is not None:
        d["wait_hc_ag"](x)
    x_c = x if x.is_contiguous() else x.contiguous()
    rows = int(x_c.shape[0])
    combined, _ = _run_ep4_block_combined_partial(block, x_c, deps=d)
    return maybe_all_reduce_partial(combined, rows, d)


def _q4s_ep4_moe_block_prefill_fake(x: torch.Tensor, block_key: str) -> torch.Tensor:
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
                "q4s_ep4_nvfp4_moe",
                "q4s_ep4_nvfp4_moe(Tensor x, Tensor gate_weight, Tensor w13_qpn, Tensor s13_qpn, "
                "Tensor g13_t, Tensor w2_qpn, Tensor s2_qpn, Tensor g2_t, "
                "int expert_lo, int expert_hi) -> Tensor",
                _q4s_ep4_nvfp4_moe_impl,
                _q4s_ep4_nvfp4_moe_fake,
            ),
            (
                "q4s_ep4_moe_block_fused",
                "q4s_ep4_moe_block_fused(Tensor x, str block_key) -> Tensor",
                _q4s_ep4_moe_block_fused_impl,
                _q4s_ep4_moe_block_fused_fake,
            ),
            (
                "q4s_ep4_moe_block_pair",
                "q4s_ep4_moe_block_pair(Tensor x, str block_key) -> (Tensor, Tensor)",
                _q4s_ep4_moe_block_pair_impl,
                _q4s_ep4_moe_block_pair_fake,
            ),
            (
                "q4s_ep4_moe_block_prefill",
                "q4s_ep4_moe_block_prefill(Tensor x, str block_key) -> Tensor",
                _q4s_ep4_moe_block_prefill_impl,
                _q4s_ep4_moe_block_prefill_fake,
            ),
        ]
    )


# ---------------------------------------------------------------------------
# Q4SEp4Sm70Experts module
# ---------------------------------------------------------------------------


class Q4SEp4Sm70Experts(nn.Module):
    """EP=4 NVFP4 routed experts on Volta sm_70 for Qwen4-35B-A3B-NVFP4."""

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

        self.is_internal_router = False
        self.runner = Ep4RunnerStub()
        self.expert_mapping: list[tuple[str, str, int, str]] = []
        self.quant_method = Ep4QuantMethod(Q4SEp4Sm70Experts)

        n13 = 2 * self.intermediate_size
        kw: dict[str, Any] = {} if device is None else {"device": device}

        self.w13_weight = nn.Parameter(
            torch.empty((self.num_experts, n13, self.hidden_size // 2), dtype=torch.uint8, **kw),
            requires_grad=False,
        )
        self.w13_weight_scale = nn.Parameter(
            torch.empty(
                (self.num_experts, n13, self.hidden_size // _Q4S_GROUP_SIZE),
                dtype=torch.float8_e4m3fn,
                **kw,
            ),
            requires_grad=False,
        )
        self.w13_weight_scale_2 = nn.Parameter(
            torch.full((self.num_experts, 2), 1e-4, dtype=torch.float32, **kw),
            requires_grad=False,
        )
        self.w2_weight = nn.Parameter(
            torch.empty(
                (self.num_experts, self.hidden_size, self.intermediate_size // 2),
                dtype=torch.uint8,
                **kw,
            ),
            requires_grad=False,
        )
        self.w2_weight_scale = nn.Parameter(
            torch.empty(
                (self.num_experts, self.hidden_size, self.intermediate_size // _Q4S_GROUP_SIZE),
                dtype=torch.float8_e4m3fn,
                **kw,
            ),
            requires_grad=False,
        )
        self.w2_weight_scale_2 = nn.Parameter(
            torch.full((self.num_experts,), 1e-4, dtype=torch.float32, **kw),
            requires_grad=False,
        )

        self._postprocessed: bool = False
        _ensure_custom_op()

    def update_expert_map(self) -> None:
        return

    def _load_one_expert_tensor(
        self, le: int, proj: str, suffix: str, tensor: torch.Tensor, weight_name: str
    ) -> str | None:
        if suffix == "input_scale":
            return None
        inter = self.intermediate_size
        if proj in ("gate_proj", "w1", "up_proj", "w3"):
            sl = slice(0, inter) if proj in ("gate_proj", "w1") else slice(inter, 2 * inter)
            s2_idx = 0 if proj in ("gate_proj", "w1") else 1
            if suffix == "weight":
                self.w13_weight.data[le, sl].copy_(tensor)
                return "w13_weight"
            if suffix == "weight_scale":
                self.w13_weight_scale.data[le, sl].copy_(tensor.view(self.w13_weight_scale.dtype))
                return "w13_weight_scale"
            if suffix == "weight_scale_2":
                self.w13_weight_scale_2.data[le, s2_idx].copy_(tensor.reshape(()).to(torch.float32))
                return "w13_weight_scale_2"
            raise ValueError(f"Q4SEp4Sm70Experts: unexpected tensor {weight_name!r}")
        if proj in ("down_proj", "w2"):
            if suffix == "weight":
                self.w2_weight.data[le].copy_(tensor)
                return "w2_weight"
            if suffix == "weight_scale":
                self.w2_weight_scale.data[le].copy_(tensor.view(self.w2_weight_scale.dtype))
                return "w2_weight_scale"
            if suffix == "weight_scale_2":
                self.w2_weight_scale_2.data[le].copy_(tensor.reshape(()).to(torch.float32))
                return "w2_weight_scale_2"
            raise ValueError(f"Q4SEp4Sm70Experts: unexpected tensor {weight_name!r}")
        raise ValueError(f"Q4SEp4Sm70Experts: unexpected projection {weight_name!r}")

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Consume checkpoint tensors under `...mlp.experts.*`, keeping only `[expert_lo, expert_hi)`."""
        loaded: set[str] = set()
        lo, hi = self.expert_lo, self.expert_hi

        for weight_name, tensor in weights:
            parts = weight_name.split(".")
            if len(parts) == 3 and parts[0].isdigit():
                e = int(parts[0])
                if not (lo <= e < hi):
                    continue
                name = self._load_one_expert_tensor(e - lo, parts[1], parts[2], tensor, weight_name)
                if name is not None:
                    loaded.add(name)
            elif weight_name in ("gate_up_proj", "gate_up_proj.weight") and tensor.dim() == 3:
                self.w13_weight.data.copy_(tensor[lo:hi])
                loaded.add("w13_weight")
            elif weight_name in ("down_proj", "down_proj.weight") and tensor.dim() == 3:
                self.w2_weight.data.copy_(tensor[lo:hi])
                loaded.add("w2_weight")
            elif weight_name.endswith(".input_scale"):
                continue
            else:
                raise ValueError(f"Q4SEp4Sm70Experts: unexpected weight key {weight_name!r}")

        return loaded

    def process_weights_after_loading(self) -> None:
        """In-place QPN fragment prepack + extension load + scratch preallocation."""
        if self._postprocessed:
            return
        self._postprocessed = True

        dev = self.w13_weight.device
        g13 = self.w13_weight_scale_2.data.to(torch.float32).contiguous()
        g2 = self.w2_weight_scale_2.data.to(torch.float32).contiguous()
        if not (torch.isfinite(g13).all() and torch.isfinite(g2).all()):
            raise RuntimeError(
                f"Q4SEp4Sm70Experts ({self.layer_name}): non-finite NVFP4 weight_scale_2"
            )
        self.w13_weight_scale_2 = nn.Parameter(g13, requires_grad=False)
        self.w2_weight_scale_2 = nn.Parameter(g2, requires_grad=False)

        w13 = self.w13_weight.data
        s13_u8 = self.w13_weight_scale.data.view(torch.uint8)
        w2 = self.w2_weight.data
        s2_u8 = self.w2_weight_scale.data.view(torch.uint8)
        for e in range(self.num_experts):
            qc, qs = _qpn_prepack(w13[e], s13_u8[e], _Q4S_GROUP_SIZE)
            w13[e].view(-1).copy_(qc)
            s13_u8[e].view(-1).copy_(qs)
            qc, qs = _qpn_prepack(w2[e], s2_u8[e], _Q4S_GROUP_SIZE)
            w2[e].view(-1).copy_(qc)
            s2_u8[e].view(-1).copy_(qs)

        self.w13_weight_scale = nn.Parameter(s13_u8.contiguous(), requires_grad=False)
        self.w2_weight_scale = nn.Parameter(s2_u8.contiguous(), requires_grad=False)

        if dev.type == "cuda":
            load_ep4_route_ext()
            preallocate_ep4_route_scratch(dev)
            load_ep4_prefill_ext()
            preallocate_ep4_prefill_scratch(
                dev,
                h=self.hidden_size,
                inter=self.intermediate_size,
                e_local=self.num_experts,
                topk=self.top_k,
            )
            if is_ep4_moe_fused_enabled() and _is_fused_device_supported(dev):
                load_ep4_moe_fused_ext()
                preallocate_ep4_moe_fused_scratch(dev)

    def forward(self, hidden_states: torch.Tensor, gate_weight: torch.Tensor) -> torch.Tensor:
        return torch.ops.vllm.q4s_ep4_nvfp4_moe(
            hidden_states,
            gate_weight,
            self.w13_weight,
            self.w13_weight_scale,
            self.w13_weight_scale_2,
            self.w2_weight,
            self.w2_weight_scale,
            self.w2_weight_scale_2,
            self.expert_lo,
            self.expert_hi,
        )


# ---------------------------------------------------------------------------
# Eligibility predicate & Qwen4ExpSparseMoeBlock hook
# ---------------------------------------------------------------------------


def _is_nvfp4_experts_layer(quant_config: Any, prefix: str) -> bool:
    """Return True iff `f"{prefix}.experts"` is quantized as NVFP4 (excludes BF16 MTP)."""
    if quant_config is None or prefix.startswith("mtp.") or ".mtp." in prefix:
        return False
    experts_prefix = f"{prefix}.experts" if prefix else "experts"

    candidates = [experts_prefix]
    if experts_prefix.startswith("language_model.model."):
        candidates.append("model.language_model." + experts_prefix[len("language_model.model.") :])
    elif experts_prefix.startswith("model.layers."):
        candidates.append("model.language_model." + experts_prefix[len("model.") :])

    is_excluded = getattr(quant_config, "is_layer_excluded", None)
    if callable(is_excluded):
        try:
            if is_excluded(experts_prefix):
                return False
        except Exception:
            pass

    resolve_algo = getattr(quant_config, "_resolve_quant_algo", None)
    if callable(resolve_algo):
        for cand in candidates:
            try:
                if resolve_algo(cand) in ("NVFP4", "W4A16_NVFP4"):
                    return True
            except Exception:
                continue
        qlayers = getattr(quant_config, "quantized_layers", None)
        if isinstance(qlayers, dict):
            for cand in candidates:
                entry = qlayers.get(cand)
                if isinstance(entry, dict) and str(entry.get("quant_algo", "")).upper() in (
                    "NVFP4",
                    "W4A16_NVFP4",
                ):
                    return True
        return False

    get_name = getattr(quant_config, "get_name", None)
    qname = str(get_name() if callable(get_name) else "").lower()
    return qname in ("modelopt_fp4", "nvfp4")


def _should_activate_q4s_ep4(vllm_config: Any, prefix: str) -> bool:
    if not should_activate_q4s_ep4_common(vllm_config, prefix, enabled=is_ep4_enabled()):
        return False
    return _is_nvfp4_experts_layer(getattr(vllm_config, "quant_config", None), prefix)


def _forward_ep4_partial(block: Any, x: torch.Tensor) -> torch.Tensor:
    """SM70 partial-HC forward: returns unreduced local partial (skinny prefill or chunked EP4)."""
    m = int(x.shape[0])
    if not torch.cuda.is_current_stream_capturing() and m >= 448:
        fast = _run_ep4_skinny_prefill_block(x, block, allow_rs_ipc=False, deps=_get_prefill_hot_deps())
        if fast is not None:
            return fast[0]
    if m <= _chunk_cap():
        combined, _ = _run_ep4_block_combined_partial(block, x.contiguous())
        return combined
    routed_partial = block.experts(x, block.gate.weight)
    return (
        routed_partial + block.shared_expert(x)
        if block.shared_expert is not None
        else routed_partial
    )


def install() -> None:
    """Install Q4S EP=4 NVFP4 MoE hook on `Qwen4ExpSparseMoeBlock` (idempotent)."""
    global _INSTALLED
    if _INSTALLED or not is_ep4_enabled():
        return
    _INSTALLED = True

    syms = import_ep4_block_vllm_syms()
    if syms is None:
        log.debug("q4sfuse.ep4_moe: vllm Qwen4ExpSparseMoeBlock unavailable")
        return

    Qwen4ExpSparseMoeBlock = syms["Qwen4ExpSparseMoeBlock"]
    if getattr(Qwen4ExpSparseMoeBlock.__init__, "_q4s_ep4_wrapped", False):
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
        if not _should_activate_q4s_ep4(vllm_config, prefix):
            self._q4s_ep4_active = False
            orig_init(self, vllm_config=vllm_config, prefix=prefix, reduce_results=reduce_results)
            return

        config, tp_rank = init_ep4_moe_block_common(self, vllm_config, prefix, reduce_results, syms)
        self.experts = Q4SEp4Sm70Experts(
            num_experts=config.num_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            ep_rank=tp_rank,
            ep_size=self.tp_size,
            prefix=f"{prefix}.experts",
        )
        self._q4s_ep4_active = True
        self._ep4_block_key = prefix or f"layer{self.layer_idx}"
        _EP4_BLOCKS[self._ep4_block_key] = self
        activated_layers[0] += 1
        if activated_layers[0] == 1:
            log.info(
                "q4sfuse.ep4_moe: activated Hybrid TP4-Attn + EP4-MoE NVFP4 on Q4S "
                "(E=256->64/rank, H=2048, I=512 full-width, top_k=8, fused_m8=%s, prealloc=%d)",
                is_ep4_moe_fused_enabled(),
                _prealloc_tokens(),
            )

    def _wrapped_forward(
        self: Any,
        hidden_states: torch.Tensor,
        already_sequence_parallel: bool = False,
    ) -> torch.Tensor:
        if not getattr(self, "_q4s_ep4_active", False):
            return orig_forward(self, hidden_states)

        orig_shape = hidden_states.shape
        x = hidden_states.view(-1, orig_shape[-1])
        if not torch.compiler.is_compiling():
            wait_hc_ag_peers_if_needed(x)
        if getattr(self, "_sm70_partial_output", False):
            return _forward_ep4_partial(self, x).view(orig_shape)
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
        if not getattr(self, "_q4s_ep4_active", False):
            assert orig_forward_partials is not None
            if hc_sequence_parallel:
                return orig_forward_partials(self, hidden_states, hc_sequence_parallel=True)
            return orig_forward_partials(self, hidden_states)
        x = hidden_states.view(-1, hidden_states.shape[-1])
        if not hc_sequence_parallel and use_sm70_decode_graph():
            if self.shared_expert is not None and _extract_fused_shared_weights(self) is None:
                return torch.ops.vllm.q4s_ep4_moe_block_pair(x, self._ep4_block_key)
            return torch.ops.vllm.q4s_ep4_moe_block_fused(x, self._ep4_block_key), None
        return torch.ops.vllm.q4s_ep4_moe_block_prefill(x, self._ep4_block_key), None

    _wrapped_init._q4s_ep4_wrapped = True  # type: ignore[attr-defined]
    Qwen4ExpSparseMoeBlock.__init__ = _wrapped_init  # type: ignore[method-assign]
    Qwen4ExpSparseMoeBlock.forward = _wrapped_forward  # type: ignore[method-assign]
    if orig_forward_partials is not None:
        Qwen4ExpSparseMoeBlock.forward_partials = _wrapped_forward_partials  # type: ignore[method-assign]


# ---------------------------------------------------------------------------
# Standalone GPU Parity & CUDA-Graph Unit Test (lazy forwarder)
# ---------------------------------------------------------------------------


def verify_parity_unit_test(*args: Any, **kwargs: Any) -> dict[str, Any]:
    from ._selftest import verify_ep4_moe_parity

    return verify_ep4_moe_parity(*args, **kwargs)
