# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""AOT/JIT loader and 3-regime Volta (sm_70) dispatch for VoltaQ68 (VQ8 & VQ6) kernels."""

from __future__ import annotations

import os
import threading
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.platforms.volta import find_csrc_root, load_sm70_ext

logger = init_logger(__name__)

_LOAD_LOCK = threading.Lock()
_EXT: Any = None
_EXT_NAME = "_neuromance_sm70_vq_C"

# Reusable per-device 32 MiB FP16 scratch for Regime C prefill dequant + zero-copy cuBLAS
_SCRATCH_MAX_ELEMS = 16 * 1024 * 1024  # 32 MiB in FP16 (e.g. 2560 x 6656 or 3328 x 4992)
_SCRATCH_WS: dict[int, torch.Tensor] = {}

_GEMV_MAX_M = int(os.environ.get("NEUROMANCE_VQ_GEMV_MAX_M", "4"))
_GEMV_MAX_M_VQ6_MED = int(os.environ.get("NEUROMANCE_VQ_GEMV_MAX_M_VQ6_MED", "3"))
_GEMV_MAX_M_VQ6_LARGE = int(os.environ.get("NEUROMANCE_VQ_GEMV_MAX_M_VQ6_LARGE", "3"))
_GEMV_MAX_M_VQ6_XLARGE = int(os.environ.get("NEUROMANCE_VQ_GEMV_MAX_M_VQ6_XLARGE", "3"))
_GEMV_MAX_M_SMALL_N = int(os.environ.get("NEUROMANCE_VQ_GEMV_MAX_M_SMALL_N", "8"))
_HMMA_MAX_M_VQ8 = int(os.environ.get("NEUROMANCE_VQ_HMMA_MAX_M", "192"))
_HMMA_MAX_M_VQ6 = int(os.environ.get("NEUROMANCE_VQ_HMMA_MAX_M_VQ6", "192"))
_HMMA_MAX_M_LM_HEAD = int(os.environ.get("NEUROMANCE_VQ_HMMA_MAX_M_LM_HEAD", "160"))
_HMMA_MAX_M_SMALL_N = int(os.environ.get("NEUROMANCE_VQ_HMMA_MAX_M_SMALL_N", "512"))
_HMMA_MAX_M_SMALL_K = int(os.environ.get("NEUROMANCE_VQ_HMMA_MAX_M_SMALL_K", "384"))


def ensure_sm70_vq_loaded(*, force_rebuild: bool = False, verbose: bool = False) -> Any:
    """Compile (AOT once per ABI) and load `_neuromance_sm70_vq_C`."""
    global _EXT
    if _EXT is not None and not force_rebuild:
        return _EXT

    with _LOAD_LOCK:
        if _EXT is not None and not force_rebuild:
            return _EXT

        csrc = find_csrc_root()
        src = csrc / "sm70_vq" / "sm70_vq_dense.cu"
        if not src.is_file():
            raise FileNotFoundError(f"sm70_vq CUDA source not found: {src}")

        rebuild = force_rebuild or os.environ.get("NEUROMANCE_SM70_VQ_REBUILD") == "1"
        logger.info_once(
            "Loading NEUROMANCE native sm_70 VoltaQ68 extension (%s)",
            _EXT_NAME,
        )
        _EXT = load_sm70_ext(
            name=_EXT_NAME,
            sources=[src],
            extra_cuda_cflags=[
                "-O3",
                "-gencode=arch=compute_70,code=sm_70",
                "--use_fast_math",
            ],
            extra_cflags=["-O3"],
            extra_ldflags=["-lcublas"],
            extra_include_paths=[csrc / "sm70_vq"],
            watch_headers=[
                csrc / "sm70_vq" / "sm70_tp4_dp_h6656.cuh",
                csrc / "sm70_vq" / "sm70_vq_fused_ext.cuh",
            ],
            is_python_module=True,
            force_rebuild=rebuild,
            verbose=verbose,
        )
        return _EXT


def clear_vq_dequant_scratch() -> None:
    """Release reusable FP16 dequant scratch (e.g. after startup profiling)."""
    _SCRATCH_WS.clear()


def preallocate_vq_scratch(
    device: torch.device,
    elems: int = _SCRATCH_MAX_ELEMS,
) -> torch.Tensor:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    ws = _SCRATCH_WS.get(dev_idx)
    if ws is None or ws.numel() < elems:
        ws = torch.empty(elems, dtype=torch.float16, device=device)
        _SCRATCH_WS[dev_idx] = ws
    return ws


def _get_scratch_ws(device: torch.device, min_elems: int) -> torch.Tensor | None:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    ws = _SCRATCH_WS.get(dev_idx)
    if ws is not None and ws.numel() >= min_elems:
        return ws
    if torch.cuda.is_current_stream_capturing():
        return None
    alloc = max(min_elems, _SCRATCH_MAX_ELEMS)
    ws = torch.empty(alloc, dtype=torch.float16, device=device)
    _SCRATCH_WS[dev_idx] = ws
    return ws


def _hmma_limit_vq8(n: int, k: int) -> int:
    if k < 512:
        return _HMMA_MAX_M_SMALL_K
    if n <= 512:
        return _HMMA_MAX_M_SMALL_N
    if n >= 16384:
        return _HMMA_MAX_M_LM_HEAD
    if k <= 1536 or n <= 1536:
        return 256
    return _HMMA_MAX_M_VQ8


def _hmma_limit_vq6(n: int, k: int) -> int:
    if k < 512:
        return _HMMA_MAX_M_SMALL_K
    if n <= 512:
        return _HMMA_MAX_M_SMALL_N
    if n >= 16384:
        return _HMMA_MAX_M_LM_HEAD
    if n < 6144:
        return 256
    return _HMMA_MAX_M_VQ6


def _gemv_limit_vq8(n: int, k: int) -> int:
    if n <= 512:
        return _GEMV_MAX_M_SMALL_N
    if n >= 16384:
        return 6
    if n <= 1536 and k >= 4096:
        return 8
    if n <= 3072 and k >= 4096:
        # WK=8 HMMA (31.8 us) beats GEMV (33.9+ us) starting at M=5!
        return 4
    if n >= 4096 and k <= 2048:
        return 2
    return _GEMV_MAX_M


def _gemv_limit_vq6(n: int, k: int) -> int:
    if n <= 512:
        return _GEMV_MAX_M_SMALL_N
    if n >= 8192 and k >= 6144:
        return _GEMV_MAX_M_VQ6_XLARGE
    if n >= 8192:
        return _GEMV_MAX_M_VQ6_LARGE
    return _GEMV_MAX_M_VQ6_MED


def pack_u6_to_vq6(u6: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack uint8 u6 `[N, K]` (values 0..63, `K % 64 == 0`) -> `(q4 [N, K/2], q2 [N, K/4])`."""
    if not u6.is_contiguous():
        u6 = u6.contiguous()
    n, k = int(u6.shape[0]), int(u6.shape[1])
    if u6.is_cuda:
        ext = ensure_sm70_vq_loaded()
        q4 = torch.empty((n, k // 2), dtype=torch.uint8, device=u6.device)
        q2 = torch.empty((n, k // 4), dtype=torch.uint8, device=u6.device)
        ext.pack_u6_to_vq6(u6, q4, q2)
        return q4, q2
    # Pure-torch CPU reference packer (bit-identical to CUDA kernel)
    u = u6.to(torch.uint8)
    lo = u & 0x0F
    q4 = lo[:, 0::2] | (lo[:, 1::2] << 4)
    hi = (u >> 4) & 0x03
    q2 = (
        hi[:, 0::4]
        | (hi[:, 1::4] << 2)
        | (hi[:, 2::4] << 4)
        | (hi[:, 3::4] << 6)
    )
    return q4.contiguous(), q2.contiguous()


def unpack_vq6_to_u6_cpu(q4: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Pure-torch CPU/GPU reference unpacker `(q4, q2)` -> `u6 [N, K]` uint8 in `0..63`."""
    n = int(q4.shape[0])
    k = int(q4.shape[1]) * 2
    lo = torch.empty((n, k), dtype=torch.uint8, device=q4.device)
    lo[:, 0::2] = q4 & 0x0F
    lo[:, 1::2] = (q4 >> 4) & 0x0F
    hi = torch.empty((n, k), dtype=torch.uint8, device=q4.device)
    hi[:, 0::4] = q2 & 0x03
    hi[:, 1::4] = (q2 >> 2) & 0x03
    hi[:, 2::4] = (q2 >> 4) & 0x03
    hi[:, 3::4] = (q2 >> 6) & 0x03
    return lo | (hi << 4)


def vq8_dequant_to_fp16(
    q_i8: torch.Tensor,
    d_f16: torch.Tensor,
    *,
    group_size: int = 64,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    q = q_i8 if q_i8.is_contiguous() else q_i8.contiguous()
    d = d_f16 if d_f16.is_contiguous() else d_f16.contiguous()
    n, k = int(q.shape[0]), int(q.shape[1])
    if out is None:
        out = torch.empty((n, k), dtype=torch.float16, device=q.device)
    if q.is_cuda:
        ext = ensure_sm70_vq_loaded()
        ext.vq8_dequant_to_fp16(q, d, out, int(group_size))
        return out
    w = (q.to(torch.float32).view(n, k // group_size, group_size) * d.to(torch.float32).unsqueeze(-1)).view(n, k)
    out.copy_(w.to(torch.float16))
    return out


def vq6_dequant_to_fp16(
    q4: torch.Tensor,
    q2: torch.Tensor,
    dm_f16: torch.Tensor,
    *,
    group_size: int = 64,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    q4c = q4 if q4.is_contiguous() else q4.contiguous()
    q2c = q2 if q2.is_contiguous() else q2.contiguous()
    dmc = dm_f16 if dm_f16.is_contiguous() else dm_f16.contiguous()
    n, k = int(q4c.shape[0]), int(q4c.shape[1]) * 2
    if out is None:
        out = torch.empty((n, k), dtype=torch.float16, device=q4c.device)
    if q4c.is_cuda:
        ext = ensure_sm70_vq_loaded()
        ext.vq6_dequant_to_fp16(q4c, q2c, dmc, out, int(group_size))
        return out
    u6 = unpack_vq6_to_u6_cpu(q4c, q2c).to(torch.float32) - 32.0
    dm = dmc.view(n, k // group_size, 2).to(torch.float32)
    w = (u6.view(n, k // group_size, group_size) * dm[..., 0:1] + dm[..., 1:2]).view(n, k)
    out.copy_(w.to(torch.float16))
    return out


def vq8_linear(
    x: torch.Tensor,
    q_i8: torch.Tensor,
    d_f16: torch.Tensor,
    *,
    group_size: int = 64,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """3-regime Volta VQ8 linear: GEMV (M<=4..8) -> 1-pass HMMA.884 -> dequant+cuBLAS."""
    orig_shape = x.shape
    x2 = x.reshape(-1, orig_shape[-1])
    m, k = int(x2.shape[0]), int(x2.shape[1])
    n = int(q_i8.shape[0])
    if m == 0:
        out = torch.empty((*orig_shape[:-1], n), dtype=x.dtype, device=x.device)
        return out

    x_fp16 = x2 if (x2.dtype == torch.float16 and x2.is_contiguous()) else x2.to(torch.float16).contiguous()
    if not x_fp16.is_cuda:
        w = vq8_dequant_to_fp16(q_i8, d_f16, group_size=group_size)
        out2 = torch.mm(x_fp16.float(), w.float().T).to(x.dtype)
        if bias is not None:
            out2.add_(bias)
        return out2.reshape(*orig_shape[:-1], n)

    ext = ensure_sm70_vq_loaded()
    q = q_i8 if q_i8.is_contiguous() else q_i8.contiguous()
    d = d_f16 if d_f16.is_contiguous() else d_f16.contiguous()
    out2 = torch.empty((m, n), dtype=torch.float16, device=x_fp16.device)

    if m <= _gemv_limit_vq8(n, k):
        ext.vq8_gemv(x_fp16, q, d, out2, int(group_size), 0)
    elif m <= _hmma_limit_vq8(n, k):
        ext.vq8_hmma_gemm(x_fp16, q, d, out2, int(group_size), -1)
    else:
        # Regime C: single-call C++ N-chunked dequant -> zero-copy cuBLAS FP16 HMMA (ldc=N)
        chunk_n = min(n, max(1, _SCRATCH_MAX_ELEMS // k))
        if chunk_n < n and chunk_n >= 64:
            chunk_n = (chunk_n // 64) * 64
        scratch = _get_scratch_ws(x_fp16.device, chunk_n * k)
        if scratch is None:
            # Inside CUDA graph capture without preallocated scratch -> fall back to 1-pass HMMA
            ext.vq8_hmma_gemm(x_fp16, q, d, out2, int(group_size), -1)
        else:
            ext.vq8_prefill_gemm(x_fp16, q, d, scratch, out2, int(group_size), int(chunk_n))

    if out2.dtype != x.dtype:
        out2 = out2.to(x.dtype)
    if bias is not None:
        out2.add_(bias)
    return out2.reshape(*orig_shape[:-1], n)


def vq6_gated_linear(
    x: torch.Tensor,
    q4: torch.Tensor,
    q2: torch.Tensor,
    dm_f16: torch.Tensor,
    *,
    group_size: int = 64,
) -> torch.Tensor:
    """Fused Volta VQ6 gate_up + SiLU-and-Mul across all M regimes."""
    orig_shape = x.shape
    x2 = x.reshape(-1, orig_shape[-1])
    m, k = int(x2.shape[0]), int(x2.shape[1])
    n = int(q4.shape[0])
    i_dim = n // 2
    if m == 0:
        return torch.empty((*orig_shape[:-1], i_dim), dtype=x.dtype, device=x.device)

    x_fp16 = x2 if (x2.dtype == torch.float16 and x2.is_contiguous()) else x2.to(torch.float16).contiguous()
    if not x_fp16.is_cuda or (k % 128) != 0 or (i_dim % 8) != 0:
        gu = vq6_linear(x_fp16, q4, q2, dm_f16, group_size=group_size)
        out2 = torch.nn.functional.silu(gu[:, :i_dim].float()) * gu[:, i_dim:].float()
        return out2.to(x.dtype).reshape(*orig_shape[:-1], i_dim)

    ext = ensure_sm70_vq_loaded()
    q4c = q4 if q4.is_contiguous() else q4.contiguous()
    q2c = q2 if q2.is_contiguous() else q2.contiguous()
    dmc = dm_f16 if dm_f16.is_contiguous() else dm_f16.contiguous()
    out2 = torch.empty((m, i_dim), dtype=torch.float16, device=x_fp16.device)

    if m <= 3 and k >= 512:
        # Regime A fused GEMV + SiLU (1 launch, 0 intermediate buffer)
        ext.vq6_gated_linear(x_fp16, q4c, q2c, dmc, out2, int(group_size), -2)
    elif 65 <= m <= 128 and n >= 8192:
        # Regime B2 fused BK=128 2D HMMA + SiLU (1 launch, 360-412 us vs 525-534 us!)
        gcfg = 3 if m <= 96 else 4
        ext.vq6_gated_linear(x_fp16, q4c, q2c, dmc, out2, int(group_size), gcfg)
    elif m <= _hmma_limit_vq6(n, k):
        # Regime B1 coalesced BK=128 HMMA (full 312/156-CTA occupancy) + native SM70 SiLU
        gu = torch.empty((m, n), dtype=torch.float16, device=x_fp16.device)
        ext.vq6_hmma_gemm(x_fp16, q4c, q2c, dmc, gu, int(group_size), -1)
        ext.sm70_silu_and_mul(gu, out2)
    else:
        # Regime C chunked dequant + cuBLAS + native SM70 SiLU
        chunk_n = min(n, max(1, _SCRATCH_MAX_ELEMS // k))
        if chunk_n < n and chunk_n >= 64:
            chunk_n = (chunk_n // 64) * 64
        scratch = _get_scratch_ws(x_fp16.device, chunk_n * k)
        gu = torch.empty((m, n), dtype=torch.float16, device=x_fp16.device)
        if scratch is None:
            ext.vq6_hmma_gemm(x_fp16, q4c, q2c, dmc, gu, int(group_size), -1)
        else:
            ext.vq6_prefill_gemm(x_fp16, q4c, q2c, dmc, scratch, gu, int(group_size), int(chunk_n))
        ext.sm70_silu_and_mul(gu, out2)

    if out2.dtype != x.dtype:
        out2 = out2.to(x.dtype)
    return out2.reshape(*orig_shape[:-1], i_dim)


def vq6_linear(
    x: torch.Tensor,
    q4: torch.Tensor,
    q2: torch.Tensor,
    dm_f16: torch.Tensor,
    *,
    group_size: int = 64,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """3-regime Volta VQ6 linear: GEMV (M<=4..8) -> 1-pass HMMA.884 -> dequant+cuBLAS."""
    orig_shape = x.shape
    x2 = x.reshape(-1, orig_shape[-1])
    m, k = int(x2.shape[0]), int(x2.shape[1])
    n = int(q4.shape[0])
    if m == 0:
        out = torch.empty((*orig_shape[:-1], n), dtype=x.dtype, device=x.device)
        return out

    x_fp16 = x2 if (x2.dtype == torch.float16 and x2.is_contiguous()) else x2.to(torch.float16).contiguous()
    if not x_fp16.is_cuda:
        w = vq6_dequant_to_fp16(q4, q2, dm_f16, group_size=group_size)
        out2 = torch.mm(x_fp16.float(), w.float().T).to(x.dtype)
        if bias is not None:
            out2.add_(bias)
        return out2.reshape(*orig_shape[:-1], n)

    ext = ensure_sm70_vq_loaded()
    q4c = q4 if q4.is_contiguous() else q4.contiguous()
    q2c = q2 if q2.is_contiguous() else q2.contiguous()
    dmc = dm_f16 if dm_f16.is_contiguous() else dm_f16.contiguous()
    out2 = torch.empty((m, n), dtype=torch.float16, device=x_fp16.device)

    if m <= _gemv_limit_vq6(n, k):
        ext.vq6_gemv(x_fp16, q4c, q2c, dmc, out2, int(group_size), 0)
    elif m <= _hmma_limit_vq6(n, k):
        ext.vq6_hmma_gemm(x_fp16, q4c, q2c, dmc, out2, int(group_size), -1)
    else:
        chunk_n = min(n, max(1, _SCRATCH_MAX_ELEMS // k))
        if chunk_n < n and chunk_n >= 64:
            chunk_n = (chunk_n // 64) * 64
        scratch = _get_scratch_ws(x_fp16.device, chunk_n * k)
        if scratch is None:
            ext.vq6_hmma_gemm(x_fp16, q4c, q2c, dmc, out2, int(group_size), -1)
        else:
            ext.vq6_prefill_gemm(x_fp16, q4c, q2c, dmc, scratch, out2, int(group_size), int(chunk_n))

    if out2.dtype != x.dtype:
        out2 = out2.to(x.dtype)
    if bias is not None:
        out2.add_(bias)
    return out2.reshape(*orig_shape[:-1], n)


def vq6_gated_linear(
    x: torch.Tensor,
    q4: torch.Tensor,
    q2: torch.Tensor,
    dm_f16: torch.Tensor,
    *,
    group_size: int = 64,
) -> torch.Tensor:
    """Fused Volta VQ6 gate_up + SiLU-and-Mul across all M regimes."""
    orig_shape = x.shape
    x2 = x.reshape(-1, orig_shape[-1])
    m, k = int(x2.shape[0]), int(x2.shape[1])
    n = int(q4.shape[0])
    i_dim = n // 2
    if m == 0:
        return torch.empty((*orig_shape[:-1], i_dim), dtype=x.dtype, device=x.device)

    x_fp16 = x2 if (x2.dtype == torch.float16 and x2.is_contiguous()) else x2.to(torch.float16).contiguous()
    if not x_fp16.is_cuda or (k % 128) != 0 or (i_dim % 8) != 0:
        gu = vq6_linear(x_fp16, q4, q2, dm_f16, group_size=group_size)
        out2 = torch.nn.functional.silu(gu[:, :i_dim].float()) * gu[:, i_dim:].float()
        return out2.to(x.dtype).reshape(*orig_shape[:-1], i_dim)

    ext = ensure_sm70_vq_loaded()
    q4c = q4 if q4.is_contiguous() else q4.contiguous()
    q2c = q2 if q2.is_contiguous() else q2.contiguous()
    dmc = dm_f16 if dm_f16.is_contiguous() else dm_f16.contiguous()
    out2 = torch.empty((m, i_dim), dtype=torch.float16, device=x_fp16.device)

    if m <= 3 and k >= 512:
        # Regime A fused GEMV + SiLU (1 launch, 0 intermediate buffer)
        ext.vq6_gated_linear(x_fp16, q4c, q2c, dmc, out2, int(group_size), -2)
    elif 65 <= m <= 128 and n >= 8192:
        # Regime B2 fused BK=128 2D HMMA + SiLU (1 launch, 360-412 us vs 525-534 us!)
        gcfg = 3 if m <= 96 else 4
        ext.vq6_gated_linear(x_fp16, q4c, q2c, dmc, out2, int(group_size), gcfg)
    elif m <= _hmma_limit_vq6(n, k):
        # Regime B1 coalesced BK=128 HMMA (full 312/156-CTA occupancy) + native SM70 SiLU
        gu = torch.empty((m, n), dtype=torch.float16, device=x_fp16.device)
        ext.vq6_hmma_gemm(x_fp16, q4c, q2c, dmc, gu, int(group_size), -1)
        ext.sm70_silu_and_mul(gu, out2)
    else:
        # Regime C chunked dequant + cuBLAS + native SM70 SiLU
        chunk_n = min(n, max(1, _SCRATCH_MAX_ELEMS // k))
        if chunk_n < n and chunk_n >= 64:
            chunk_n = (chunk_n // 64) * 64
        scratch = _get_scratch_ws(x_fp16.device, chunk_n * k)
        gu = torch.empty((m, n), dtype=torch.float16, device=x_fp16.device)
        if scratch is None:
            ext.vq6_hmma_gemm(x_fp16, q4c, q2c, dmc, gu, int(group_size), -1)
        else:
            ext.vq6_prefill_gemm(x_fp16, q4c, q2c, dmc, scratch, gu, int(group_size), int(chunk_n))
        ext.sm70_silu_and_mul(gu, out2)

    if out2.dtype != x.dtype:
        out2 = out2.to(x.dtype)
    return out2.reshape(*orig_shape[:-1], i_dim)


def vq8_embedding(
    indices: torch.Tensor,
    q_i8: torch.Tensor,
    d_f16: torch.Tensor,
    *,
    group_size: int = 64,
    dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    orig_shape = indices.shape
    idx_flat = indices.reshape(-1).to(torch.int64).contiguous()
    h = int(q_i8.shape[1])
    out = torch.empty((idx_flat.numel(), h), dtype=torch.float16, device=q_i8.device)
    if idx_flat.numel() > 0:
        if q_i8.is_cuda:
            ext = ensure_sm70_vq_loaded()
            ext.vq8_embedding(
                idx_flat,
                q_i8.contiguous(),
                d_f16.contiguous(),
                out,
                int(group_size),
            )
        else:
            rows_q = q_i8[idx_flat.clamp(0, q_i8.shape[0] - 1)]
            rows_d = d_f16[idx_flat.clamp(0, q_i8.shape[0] - 1)]
            out = vq8_dequant_to_fp16(rows_q, rows_d, group_size=group_size)
            mask = (idx_flat < 0) | (idx_flat >= q_i8.shape[0])
            if mask.any():
                out[mask] = 0
    if dtype != torch.float16:
        out = out.to(dtype)
    return out.reshape(*orig_shape, h)


def vq6_embedding(
    indices: torch.Tensor,
    q4: torch.Tensor,
    q2: torch.Tensor,
    dm_f16: torch.Tensor,
    *,
    group_size: int = 64,
    dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    orig_shape = indices.shape
    idx_flat = indices.reshape(-1).to(torch.int64).contiguous()
    h = int(q4.shape[1]) * 2
    out = torch.empty((idx_flat.numel(), h), dtype=torch.float16, device=q4.device)
    if idx_flat.numel() > 0:
        if q4.is_cuda:
            ext = ensure_sm70_vq_loaded()
            ext.vq6_embedding(
                idx_flat,
                q4.contiguous(),
                q2.contiguous(),
                dm_f16.contiguous(),
                out,
                int(group_size),
            )
        else:
            clamped = idx_flat.clamp(0, q4.shape[0] - 1)
            out = vq6_dequant_to_fp16(
                q4[clamped], q2[clamped], dm_f16[clamped], group_size=group_size
            )
            mask = (idx_flat < 0) | (idx_flat >= q4.shape[0])
            if mask.any():
                out[mask] = 0
    if dtype != torch.float16:
        out = out.to(dtype)
    return out.reshape(*orig_shape, h)
