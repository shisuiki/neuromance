# SPDX-License-Identifier: Apache-2.0
"""Volta SM70 FP8 QPN8 channel-row dispatch compat (`vllm.model_executor.kernels.linear.qpn.fp8`)."""

from __future__ import annotations

from typing import Any

import torch

from vllm.platforms.sm70_qpn import (
    _get_prefill_workspace,
    ensure_sm70_qpn_loaded,
)


def _get_sm70_fp8_prefill_exact_dense_workspace(codes: torch.Tensor) -> torch.Tensor | None:
    return _get_prefill_workspace(codes.device, int(codes.numel()), allow_alloc=True)


def dispatch_channel_rows(
    out: torch.Tensor,
    x: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    split_k: int,
    accumulator_chains: int,
    prefetch_codes: bool,
    gated_silu: bool,
    native_policy: Any = None,
) -> None:
    """Dispatch FP8 QPN8 linear rows onto NEUROMANCE's `_neuromance_sm70_qpn_C` kernels."""
    del native_policy
    m = int(x.shape[0])
    if m == 0:
        return
    qpn_ops = ensure_sm70_qpn_loaded()
    k = int(x.shape[1])
    n_pad = int(codes.shape[1])
    if m <= 8:
        ws_ptr = 0
    else:
        ws = _get_prefill_workspace(x.device, k * n_pad, allow_alloc=True)
        ws_ptr = int(ws.data_ptr()) if ws is not None else 0
    qpn_ops.fp8_qpn8_dispatch_sm70_out(
        out,
        ws_ptr,
        x,
        codes,
        scales,
        int(split_k),
        int(accumulator_chains),
        bool(prefetch_codes),
        bool(gated_silu),
    )
