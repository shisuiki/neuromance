# SPDX-License-Identifier: Apache-2.0
"""Dense prefill helpers bridging `flash_v100.dense_prefill` to `flash_attn_v100`
and NEUROMANCE's native SM70 D=256 cuBLAS+FP32-softmax causal prefill kernel."""

from __future__ import annotations

from typing import Any

import torch


def _fa():
    import flash_attn_v100

    return flash_attn_v100


def _get_d256_op():
    try:
        from vllm.platforms.sm70_flashnext import ensure_sm70_d256_loaded

        ns = ensure_sm70_d256_loaded()
        return getattr(ns, "causal_prefill_fwd", None) if ns is not None else None
    except Exception:
        return None


def uniform_cu_seqlens(cu_seqlens: torch.Tensor | None) -> int | None:
    """Return the common sequence length if all spans in ``cu_seqlens`` are equal.

    Returns ``None`` if ragged, empty, or unsupported. Avoids GPU sync when a
    CPU tensor is passed.
    """
    if cu_seqlens is None or cu_seqlens.numel() < 2:
        return None
    lens = cu_seqlens[1:] - cu_seqlens[:-1]
    first = int(lens[0].item())
    if first <= 0:
        return None
    if lens.numel() > 1 and not bool((lens == first).all().item()):
        return None
    return first


def profile_sm70_prefill_workspace(*args: Any, **kwargs: Any) -> None:
    return None


def profile_sm70_long_prefix_workspaces(*args: Any, **kwargs: Any) -> None:
    return None


def try_sm70_fa2_d256_prefill(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    cu_seqlens_q: torch.Tensor | None = None,
    cu_seqlens_k: torch.Tensor | None = None,
    max_seqlen_q: int = 0,
    max_seqlen_k: int = 0,
    softmax_scale: float,
    causal: bool = True,
    window_size: tuple[int, int] = (-1, -1),
    out: torch.Tensor | None = None,
    seqused_k: torch.Tensor | None = None,
    block_table: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Fast SM70 D=256 causal prefill via FP16->FP32 cuBLAS HMMA + FP32 softmax."""
    del cu_seqlens_q, cu_seqlens_k, seqused_k
    if (
        not causal
        or window_size != (-1, -1)
        or block_table is not None
        or query.dtype != torch.float16
        or key.dtype != torch.float16
        or value.dtype != torch.float16
        or not query.is_cuda
        or torch.cuda.is_current_stream_capturing()
    ):
        return None

    if query.ndim == 4:
        if query.shape[0] != 1 or key.ndim != 4 or key.shape[0] != 1 or value.shape != key.shape:
            return None
        q3 = query.squeeze(0)
        k3 = key.squeeze(0)
        v3 = value.squeeze(0)
        is_4d = True
    elif query.ndim == 3:
        if key.ndim != 3 or value.shape != key.shape:
            return None
        q3 = query
        k3 = key
        v3 = value
        is_4d = False
    else:
        return None

    q_len, h_q, d = q3.shape
    k_len, h_kv, dk = k3.shape
    if (
        d != 256
        or dk != 256
        or h_kv <= 0
        or h_q % h_kv != 0
        or q_len < 64
        or k_len < q_len
    ):
        return None
    if max_seqlen_q > 0 and max_seqlen_q != q_len:
        return None
    if max_seqlen_k > 0 and max_seqlen_k != k_len:
        return None

    op = _get_d256_op()
    if op is None:
        return None

    if out is None:
        o_ret = torch.empty_like(query)
        o3 = o_ret.squeeze(0) if is_4d else o_ret
    else:
        o_ret = out
        o3 = out.squeeze(0) if (is_4d and out.ndim == 4) else out
    op(q3, k3, v3, o3, float(softmax_scale))
    return o_ret


def flash_v100_dense_prefill(
    *,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
    query_start_loc: Any,
    num_actual_tokens: int,
    softmax_scale: float,
    causal: bool = True,
    window_size: tuple[int, int] = (-1, -1),
    query_start_loc_device: torch.Tensor | None = None,
) -> torch.Tensor:
    del query_start_loc_device
    fa = _fa()
    q = query[:num_actual_tokens]
    k = key[:num_actual_tokens]
    v = value[:num_actual_tokens]
    o = output[:num_actual_tokens]

    def _run_seq(qi: torch.Tensor, ki: torch.Tensor, vi: torch.Tensor, oi: torch.Tensor) -> None:
        if (
            causal
            and window_size == (-1, -1)
            and qi.shape[-1] == 256
            and qi.shape[0] >= 128
            and try_sm70_fa2_d256_prefill(
                qi,
                ki,
                vi,
                softmax_scale=float(softmax_scale),
                causal=True,
                window_size=window_size,
                out=oi,
            )
            is not None
        ):
            return
        fa.flash_attn_func(
            q=qi.unsqueeze(0),
            k=ki.unsqueeze(0),
            v=vi.unsqueeze(0),
            softmax_scale=float(softmax_scale),
            causal=causal,
            window_size=window_size,
            out=oi.unsqueeze(0),
        )

    if query_start_loc is None or len(query_start_loc) <= 2:
        if num_actual_tokens > 0:
            _run_seq(q, k, v, o)
        return output

    qsl_list = (
        query_start_loc.tolist()
        if isinstance(query_start_loc, torch.Tensor)
        else [int(x) for x in query_start_loc]
    )
    for i in range(len(qsl_list) - 1):
        qs = int(qsl_list[i])
        qe = min(int(qsl_list[i + 1]), num_actual_tokens)
        if qe <= qs:
            continue
        _run_seq(q[qs:qe], k[qs:qe], v[qs:qe], o[qs:qe])
    return output
