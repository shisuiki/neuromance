# SPDX-License-Identifier: Apache-2.0
"""Volta sm_70 CUDA extension loader & wrapper for Inkling2 relative-bias prefill attention.

Provides a drop-in fused replacement for `rel_attention` + `gate_sink` in `attention_sm70.py`
backed by `csrc/attn_rel_pf.cu` (zero-spill HMMA.884, FP8 E4M3FN & FP16 paged KV, sheared
`rel_logits` with far-past skip, fused `gate_sink`, CUDA-graph safe).
"""

from __future__ import annotations

import importlib.util
import os
import pathlib
from typing import Any

import torch

_EXT: Any = None


def _ext_dir() -> pathlib.Path:
    env_dir = os.environ.get("INKLING_V100_EXT_DIR")
    if env_dir:
        p = pathlib.Path(env_dir)
    else:
        p = pathlib.Path(__file__).resolve().parents[1] / "_ext"
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_attn_rel_pf_ext(verbose: bool = False) -> Any:
    """Build (if needed) and import `inkling_attn_rel_pf` from `csrc/attn_rel_pf.cu`."""
    global _EXT
    if _EXT is not None:
        return _EXT

    from ..sm70_build import load_sm70_cuda_ext

    csrc_path = pathlib.Path(__file__).resolve().parents[1] / "csrc" / "attn_rel_pf.cu"
    _EXT = load_sm70_cuda_ext(
        name="inkling_attn_rel_pf",
        sources=[csrc_path],
        build_dir=_ext_dir() / "attn_rel_pf",
        extra_cuda_cflags=[
            "-O3",
            "-gencode=arch=compute_70,code=sm_70",
            "-std=c++17",
            "--ptxas-options=-v",
        ],
        extra_cflags=["-O3", "-std=c++17"],
        verbose=verbose,
    )
    return _EXT


def rel_prefill_attention_cuda(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    rel_logits: torch.Tensor,
    gate: torch.Tensor,
    sinks: torch.Tensor,
    out: torch.Tensor,
    *,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_query_len: int,
    softmax_scale: float,
    window: int,
    num_actual_tokens: int | None = None,
    config_override: int = 0,
) -> None:
    """Volta sm_70 CUDA relative-bias GQA prefill attention with fused `gate_sink`."""
    num_tokens, _, head_dim = q.shape
    if num_tokens == 0:
        return
    assert head_dim == 128, f"attn_rel_pf_cuda requires head_dim=128, got {head_dim}"

    is_fp8_kv = key_cache.element_size() == 1
    kc_arg = key_cache.view(torch.uint8) if is_fp8_kv else key_cache
    vc_arg = value_cache.view(torch.uint8) if is_fp8_kv else value_cache
    act_tokens = num_tokens if num_actual_tokens is None else int(num_actual_tokens)

    ext = load_attn_rel_pf_ext()
    ext.attn_rel_pf_forward(
        q,
        kc_arg,
        vc_arg,
        rel_logits,
        gate,
        sinks,
        out,
        block_table,
        cache_seqlens,
        cu_seqlens_q,
        int(max_query_len),
        int(act_tokens),
        float(softmax_scale),
        int(window),
        int(config_override),
    )
