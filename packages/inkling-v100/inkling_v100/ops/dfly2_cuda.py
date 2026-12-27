# SPDX-License-Identifier: Apache-2.0
"""Consolidated Volta (sm_70) CUDA extension loaders & helpers for Inkling-2-Mini DFly2-KV.

Unifies the 4 DFly2-internal extensions:
  - `dfly2_ops.cu`: Stage A/B/C fused ops + context attention + direct-push embed exchange
  - `dfly2_w4.cu`: symmetric INT4-g32 HMMA.884 GEMM/GEMV
  - `dfly2_screen.cu`: rotated 1-bit Hadamard screen (9 x H_256) + exact W4-g32 top-64 rerank
  - `tp4_dp.cu`: TP4 NVLink sentinel DirectPush IPC mailbox
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from typing import Any

import torch
import torch.distributed as dist

from ._cuda_loader import get_empty_f32, load_ext, preallocate_split_kv_workspace

log = logging.getLogger(__name__)

# ------------------------------------------------------------------ 1. DFly2 core ops (dfly2_ops.cu)

_OPS_EXT: Any = None
_OPS_WS: dict[tuple[str, int | None], tuple[torch.Tensor, torch.Tensor]] = {}


def load_dfly2_ops_ext(verbose: bool = False) -> Any:
    """Build (if needed) and import `inkling_dfly2_ops` from `csrc/dfly2_ops.cu`."""
    global _OPS_EXT
    if _OPS_EXT is None:
        _OPS_EXT = load_ext("inkling_dfly2_ops", "dfly2_ops.cu", "dfly2_ops", verbose=verbose)
    return _OPS_EXT


def preallocate_dfly2_workspace(
    slots: int = 32768,
    head_dim: int = 256,
    device: torch.device | str | int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pre-allocate persistent split-KV workspace `(o_part, ml_part)` outside CUDA graph capture."""
    return preallocate_split_kv_workspace(
        _OPS_WS,
        slots=slots,
        head_dim=head_dim,
        default_slots=32768,
        tag="dfly2_cuda",
        device=device,
    )


def empty_f32(device: torch.device) -> torch.Tensor:
    return get_empty_f32(device)


def plan_dfly2_splits(is_local: bool, num_reqs: int, q: int) -> int:
    """Wave-aligned split-KV count on 80-SM Volta V100."""
    work = max(1, num_reqs * 2)  # 2 KV heads
    if is_local:
        if work <= 4:
            return 8 if q > 1 else 4
        if work <= 16:
            return 4 if q > 1 else 2
        return 1
    # Global L23: align CTAs to 80 SMs (keep S <= 32 for single-pass warp combine)
    if work <= 2:
        return 32
    if work <= 4:
        return 20
    if work <= 16:
        return 10
    if work <= 32:
        return 5
    return 2


# ------------------------------------------------------------------ 2. DFly2 W4-g32 GEMM (dfly2_w4.cu)

_W4_EXT: Any = None


def load_dfly2_w4_ext(verbose: bool = False) -> Any:
    global _W4_EXT
    if _W4_EXT is None:
        _W4_EXT = load_ext(
            "inkling_dfly2_w4",
            "dfly2_w4.cu",
            "dfly2_w4",
            fast_math=True,
            ptxas_v=False,
            watch_headers=("w4_g32_gemm.cuh", "tp4_dp.cuh"),
            verbose=verbose,
        )
    return _W4_EXT


# --------------------------------------------------------------- 3. Hadamard screen (dfly2_screen.cu)

HD = 2304
NG = 9
BLK_H = 256
SEED = 1234

_SCREEN_EXT: Any = None


def load_dfly2_screen_ext(verbose: bool = False) -> Any:
    global _SCREEN_EXT
    if _SCREEN_EXT is None:
        _SCREEN_EXT = load_ext(
            "inkling_dfly2_screen",
            "dfly2_screen.cu",
            "dfly2_screen",
            fast_math=True,
            ptxas_v=False,
            verbose=verbose,
        )
    return _SCREEN_EXT


def rotation_signs(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(D [9, 256] f32 +-1, dbits [72] int32)` matching `fwht_256`."""
    g = torch.Generator().manual_seed(SEED)
    d = (torch.randint(0, 2, (NG, BLK_H), generator=g) * 2 - 1).float().to(device)
    neg = (d < 0).view(NG * 8, 32).to(torch.int64)
    sh = torch.arange(32, device=device, dtype=torch.int64).view(1, 32)
    w = (neg << sh).sum(dim=1)
    dbits = torch.where(w >= (1 << 31), w - (1 << 32), w).to(torch.int32).contiguous()
    return d, dbits


def hadamard_256(device: torch.device) -> torch.Tensor:
    h = torch.ones((1, 1), dtype=torch.float32, device=device)
    while h.shape[0] < BLK_H:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h * (1.0 / 16.0)


def pack_codes_256(neg: torch.Tensor) -> torch.Tensor:
    """Pack `[V_pad, 2304]` bool (`r < 0`) -> `[V_pad/8, 9, 32, 2]` int32 for `dfly2_screen.cu`."""
    v = neg.shape[0]
    assert v % 8 == 0 and neg.shape[1] == HD
    b = neg.view(v, NG, 2, 8, 4, 2, 2).to(torch.int64)
    sh = (
        16 * torch.arange(2, device=neg.device).view(1, 2)
        + 2 * torch.arange(8, device=neg.device).view(8, 1, 1)
        + torch.arange(2, device=neg.device).view(1, 2, 1)
    ).view(8, 1, 2, 2)
    words = (b << sh).sum(dim=(3, 5, 6))
    words = torch.where(words >= (1 << 31), words - (1 << 32), words).to(torch.int32)
    u = v // 8
    words = words.view(u, 2, 4, NG, 2, 4)
    return words.permute(0, 3, 1, 5, 2, 4).reshape(u, NG, 32, 2).contiguous()


@torch.no_grad()
def build_screen_codes(
    rows_fn: Callable[[int, int], torch.Tensor],
    v_valid: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build `(dbits [72], codes [V_pad/8, 9, 32, 2], rowf [V_pad], rowpb [V_pad])` in ~0.15s on V100."""
    v_pad = ((v_valid + 7) // 8) * 8
    d, dbits = rotation_signs(device)
    h256 = hadamard_256(device)
    codes = torch.zeros((v_pad // 8, NG, 32, 2), dtype=torch.int32, device=device)
    rowf = torch.zeros((v_pad,), dtype=torch.float32, device=device)
    rowpb = torch.zeros((v_pad,), dtype=torch.float32, device=device)

    step = 4096
    for s0 in range(0, v_valid, step):
        s1 = min(s0 + step, v_valid)
        wf = rows_fn(s0, s1).float()
        n = s1 - s0
        n_pad = ((n + 7) // 8) * 8
        if n_pad != n:
            wf_pad = torch.zeros((n_pad, HD), dtype=torch.float32, device=device)
            wf_pad[:n].copy_(wf)
            wf = wf_pad
        rot = torch.matmul(wf.view(n_pad, NG, BLK_H) * d.unsqueeze(0), h256.t()).reshape(n_pad, HD)
        rf = rot.pow(2).sum(dim=1) / rot.abs().sum(dim=1).clamp_min(1e-30)
        neg = rot < 0
        pb = neg.sum(dim=1).float()
        rowf[s0:s1].copy_(rf[:n])
        rowpb[s0:s1].copy_(pb[:n])
        codes[s0 // 8 : (s0 + n_pad) // 8].copy_(pack_codes_256(neg))
    return dbits, codes, rowf, rowpb


# ----------------------------------------------------------- 4. TP4 DirectPush mailbox (tp4_dp.cu)

_DP_EXT: Any = None
_DP_INIT_ATTEMPTED: bool = False
_DP_INIT_OK: bool = False
_DP_HANDLES: tuple[int, int, int, int, int, int] | None = None
_DP_LOCAL_PTR: int = 0


def load_tp4_dp_ext(verbose: bool = False) -> Any:
    global _DP_EXT
    if _DP_EXT is None:
        _DP_EXT = load_ext(
            "inkling_tp4_dp",
            "tp4_dp.cu",
            "tp4_dp",
            fast_math=True,
            ptxas_v=False,
            watch_headers=("tp4_dp.cuh",),
            verbose=verbose,
        )
    return _DP_EXT


def init_tp4_dp(group: dist.ProcessGroup | None = None) -> bool:
    """Initialize TP4 NVLink sentinel DirectPush mailbox once across TP4 ranks (idempotent)."""
    global _DP_INIT_ATTEMPTED, _DP_INIT_OK, _DP_HANDLES, _DP_LOCAL_PTR
    if _DP_INIT_ATTEMPTED:
        return _DP_INIT_OK
    _DP_INIT_ATTEMPTED = True
    if os.environ.get("INKLING_DFLY2_DP", "1").strip() == "0":
        return False
    if not dist.is_available() or not dist.is_initialized():
        return False
    if group is None:
        from vllm.distributed import get_tp_group

        tp = get_tp_group()
        group = tp.cpu_group
        world_size = tp.world_size
        rank = tp.rank_in_group
    else:
        world_size = dist.get_world_size(group)
        rank = dist.get_rank(group)
    if world_size != 4:
        return False

    ext = load_tp4_dp_ext()
    local_ptr = ext.alloc_buf()
    _DP_LOCAL_PTR = local_ptr
    my_h = ext.ipc_handle(local_ptr)
    hs: list[bytes | None] = [None] * world_size
    dist.all_gather_object(hs, my_h, group=group)
    ptrs = [local_ptr if q == rank else ext.ipc_open(hs[q]) for q in range(world_size)]
    h = ext.init(ptrs, rank)
    dist.barrier(group=group)
    _DP_HANDLES = (int(h[0]), int(h[1]), int(h[2]), int(h[3]), int(h[4]), int(h[5]))
    _DP_INIT_OK = True
    if rank == 0:
        log.info(
            "inkling_v100.tp4_dp: TP4 sentinel DirectPush mailbox ready (max_rows=%d, %.1f MiB/rank)",
            ext.max_rows(),
            ext.buf_bytes() / (1 << 20),
        )
    return True


def dp_ready() -> bool:
    return _DP_INIT_OK and _DP_HANDLES is not None


def dp_handles() -> tuple[int, int, int, int, int, int]:
    assert _DP_HANDLES is not None, "inkling_v100.tp4_dp not initialized"
    return _DP_HANDLES
