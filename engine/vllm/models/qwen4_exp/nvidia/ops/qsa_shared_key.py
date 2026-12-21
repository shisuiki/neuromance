# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native Volta (sm_70) HMMA.884 QSA indexer scoring and fused Top-512."""

from __future__ import annotations

import torch

from vllm.logger import init_logger
from vllm.platforms.sm70_qsa import ensure_sm70_qsa_loaded, is_sm70_qsa_enabled
from vllm.platforms.volta import is_volta_gpu

logger = init_logger(__name__)

_HIST_BINS = 512
_TOPK = 512
_MAX_TIE_CAP = 8192
_MAX_ROWS = 64
_TOPK_WS: dict[torch.device, tuple[torch.Tensor, ...]] = {}
_SCORES_WS: dict[torch.device, torch.Tensor] = {}
_VIS_WS: dict[torch.device, torch.Tensor] = {}


def _fused_topk_workspace(device: torch.device) -> tuple[torch.Tensor, ...]:
    ws = _TOPK_WS.get(device)
    if ws is None:
        ws = (
            torch.zeros((_MAX_ROWS, _HIST_BINS), dtype=torch.int32, device=device),
            torch.empty((_MAX_ROWS, _TOPK), dtype=torch.int32, device=device),
            torch.empty((_MAX_ROWS, _MAX_TIE_CAP), dtype=torch.int32, device=device),
            torch.empty((_MAX_ROWS, _MAX_TIE_CAP), dtype=torch.int32, device=device),
            torch.zeros((_MAX_ROWS, 8), dtype=torch.int32, device=device),
        )
        _TOPK_WS[device] = ws
    return ws


def _scores_workspace(
    device: torch.device, m: int, columns: int
) -> tuple[torch.Tensor, torch.Tensor]:
    vis = _VIS_WS.get(device)
    if vis is None:
        vis = torch.empty((_MAX_ROWS,), dtype=torch.int32, device=device)
        _VIS_WS[device] = vis
    need = m * columns
    buf = _SCORES_WS.get(device)
    if buf is not None and buf.numel() >= need:
        return buf[:need].view(m, columns), vis[:m]
    if not torch.cuda.is_current_stream_capturing():
        alloc_elems = _MAX_ROWS * columns
        buf = torch.empty((alloc_elems,), dtype=torch.float32, device=device)
        _SCORES_WS[device] = buf
        return buf[:need].view(m, columns), vis[:m]
    return (
        torch.empty((m, columns), dtype=torch.float32, device=device),
        vis[:m],
    )


def load_operator() -> bool:
    if not is_sm70_qsa_enabled():
        return False
    try:
        ensure_sm70_qsa_loaded()
    except Exception as exc:
        logger.debug("SM70 QSA extension load failed: %s", exc)
        return False
    return hasattr(torch.ops, "vllm_sm70_qsa_indexer") and hasattr(
        torch.ops.vllm_sm70_qsa_indexer, "run_topk"
    )


def _run_topk_chunk(
    q: torch.Tensor,
    cache: torch.Tensor,
    table: torch.Tensor,
    requests: torch.Tensor,
    positions: torch.Tensor,
    lengths: torch.Tensor,
    compress: int,
    columns: int,
    divisor: float,
    out_blocks: torch.Tensor,
) -> bool:
    m = int(q.shape[0])
    if (
        not is_volta_gpu(q.device.index)
        or not (1 <= m <= _MAX_ROWS)
        or q.shape[1:] != (4, 128)
        or q.dtype != torch.float16
        or cache.dtype != torch.float16
        or out_blocks.shape != (m, _TOPK)
        or out_blocks.dtype != torch.int32
        or not out_blocks.is_contiguous()
        or table.dtype != torch.int32
        or requests.dtype != torch.int32
        or lengths.dtype != torch.int32
        or positions.dtype not in (torch.int32, torch.int64)
        or not load_operator()
    ):
        return False
    ws_hist, ws_greater, ws_tie_keys, ws_tie_idx, ws_meta = _fused_topk_workspace(
        q.device
    )
    scores, visible = _scores_workspace(q.device, m, columns)
    torch.ops.vllm_sm70_qsa_indexer.run_topk(
        out_blocks,
        scores,
        visible,
        ws_hist,
        ws_greater,
        ws_tie_keys,
        ws_tie_idx,
        ws_meta,
        q,
        cache,
        table,
        requests.contiguous(),
        positions.contiguous(),
        lengths.contiguous(),
        float(divisor),
        int(compress),
    )
    logger.info_once(
        "NEUROMANCE SM70 native HMMA QSA indexer + exact Top-512 enabled (M=%d).",
        m,
    )
    return True


def maybe_shared_key_topk(
    q: torch.Tensor,
    cache: torch.Tensor,
    table: torch.Tensor,
    requests: torch.Tensor,
    positions: torch.Tensor,
    lengths: torch.Tensor,
    compress: int,
    columns: int,
    divisor: float,
    out_blocks: torch.Tensor,
) -> bool:
    """Run native SM70 HMMA QSA scoring + Top-512 (auto-chunked for M > 64)."""
    m = int(q.shape[0])
    if m == 0:
        return True
    if m <= _MAX_ROWS:
        return _run_topk_chunk(
            q,
            cache,
            table,
            requests,
            positions,
            lengths,
            compress,
            columns,
            divisor,
            out_blocks,
        )
    if (
        out_blocks.ndim != 2
        or out_blocks.shape != (m, _TOPK)
        or out_blocks.dtype != torch.int32
        or not out_blocks.is_contiguous()
        or q.shape[1:] != (4, 128)
        or q.dtype != torch.float16
        or cache.dtype != torch.float16
    ):
        return False
    for start in range(0, m, _MAX_ROWS):
        stop = min(start + _MAX_ROWS, m)
        if not _run_topk_chunk(
            q[start:stop],
            cache,
            table,
            requests[start:stop],
            positions[start:stop],
            lengths,
            compress,
            columns,
            divisor,
            out_blocks[start:stop],
        ):
            return False
    return True
