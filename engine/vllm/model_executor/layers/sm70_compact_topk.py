# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lossless FP16-source Top-64 selection on Volta (sm_70)."""

from __future__ import annotations

import torch

from vllm.platforms.sm70_comm import ensure_sm70_comm_loaded, is_sm70_comm_enabled
from vllm.platforms.volta import is_volta_gpu


def compact_half_topk(
    logits: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return a sorted top-64 probe (auto-chunked in 64-row slices for M <= 256)."""
    if (
        not logits.is_cuda
        or logits.dtype != torch.float16
        or logits.ndim != 2
        or not 1 <= logits.shape[0] <= 256
        or logits.stride(1) != 1
        or logits.stride(0) > (2**31 - 1) // logits.shape[0]
        or not is_sm70_comm_enabled()
        or not is_volta_gpu(logits.device.index)
    ):
        return None
    ensure_sm70_comm_loaded()
    if not hasattr(torch.ops._C, "sm70_compact_half_topk_out"):
        return None
    wide_rev = getattr(torch.ops._C, "sm70_compact_half_topk_wide_revision", None)
    max_width = 524288 if (wide_rev is not None and wide_rev() >= 1) else 65535
    if not 64 <= logits.shape[1] <= max_width:
        return None
    rows, width = logits.shape
    chunk_rows = min(rows, 64)
    if width <= 65535:
        partial = torch.empty(
            (chunk_rows, ((width + 1023) // 1024) * 64),
            dtype=torch.uint32,
            device=logits.device,
        )
    else:
        w1 = ((width + 1023) // 1024) * 64
        w2 = ((w1 + 1023) // 1024) * 64
        partial = torch.empty(
            (chunk_rows, w1 + w2),
            dtype=torch.int64,
            device=logits.device,
        )
    values = torch.empty((rows, 64), dtype=torch.float32, device=logits.device)
    ids = torch.empty((rows, 64), dtype=torch.int64, device=logits.device)
    if rows <= 64:
        torch.ops._C.sm70_compact_half_topk_out(logits, partial, values, ids, 64)
        return values, ids
    for start in range(0, rows, 64):
        stop = min(start + 64, rows)
        n = stop - start
        torch.ops._C.sm70_compact_half_topk_out(
            logits[start:stop],
            partial[:n],
            values[start:stop],
            ids[start:stop],
            64,
        )
    return values, ids
