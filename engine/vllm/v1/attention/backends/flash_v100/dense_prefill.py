# SPDX-License-Identifier: Apache-2.0
"""Dense prefill helpers bridging `flash_v100.dense_prefill` to `flash_attn_v100`."""

from __future__ import annotations

from typing import Any

import torch


def _fa():
    import flash_attn_v100

    return flash_attn_v100


def profile_sm70_prefill_workspace(*args: Any, **kwargs: Any) -> None:
    return None


def profile_sm70_long_prefix_workspaces(*args: Any, **kwargs: Any) -> None:
    return None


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
    fa = _fa()
    q = query[:num_actual_tokens]
    k = key[:num_actual_tokens]
    v = value[:num_actual_tokens]
    o = output[:num_actual_tokens]
    if query_start_loc is None or len(query_start_loc) <= 2:
        if num_actual_tokens > 0:
            fa.flash_attn_func(
                q=q.unsqueeze(0),
                k=k.unsqueeze(0),
                v=v.unsqueeze(0),
                softmax_scale=float(softmax_scale),
                causal=causal,
                window_size=window_size,
                out=o.unsqueeze(0),
            )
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
        fa.flash_attn_func(
            q=q[qs:qe].unsqueeze(0),
            k=k[qs:qe].unsqueeze(0),
            v=v[qs:qe].unsqueeze(0),
            softmax_scale=float(softmax_scale),
            causal=causal,
            window_size=window_size,
            out=o[qs:qe].unsqueeze(0),
        )
    return output
