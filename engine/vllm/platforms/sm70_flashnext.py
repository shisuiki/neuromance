# SPDX-License-Identifier: Apache-2.0
"""Volta (`sm_70`) high-throughput prefill operators AOT kernel loader.

Compiles and loads `engine/csrc/sm70_flashnext/flashnext_prefill_sm70.cu`
once per ABI, registering `torch.ops.vllm_sm70_fn_prefill.*`:
- `gdn_chunk_fwd_fused_sm70` / `gdn_rmsnorm_gated_d128` (single-pass HMMA GDN)
- `qsa_sparse_page4_plan_sm70` / `qsa_sparse_page4_fwd_d256_sm70` (native G=4/8 QSA)
- `hc_split_silu_h256` / `hc_up_gate_mix_h2048` / `hc_p2p_*` (TP4 HC prefill)
"""

from __future__ import annotations

import os
import threading
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.platforms.volta import find_csrc_root, is_volta_gpu, load_sm70_ext

logger = init_logger(__name__)

_EXT_NAME = "_neuromance_sm70_flashnext_C"
_LOAD_LOCK = threading.Lock()
_LOADED = False
_FAILED = False


def is_sm70_flashnext_enabled() -> bool:
    flag = os.environ.get("NEUROMANCE_SM70_FLASHNEXT", "1").strip().lower()
    if flag in ("0", "false", "no", "off"):
        return False
    return is_volta_gpu()


def ensure_sm70_flashnext_loaded() -> Any | None:
    """Compile (AOT once per ABI) and load `_neuromance_sm70_flashnext_C`."""
    global _LOADED, _FAILED
    if _LOADED:
        return getattr(torch.ops, "vllm_sm70_fn_prefill", None)
    if _FAILED or not is_sm70_flashnext_enabled():
        return None

    with _LOAD_LOCK:
        if _LOADED:
            return getattr(torch.ops, "vllm_sm70_fn_prefill", None)
        if _FAILED:
            return None
        ns = getattr(torch.ops, "vllm_sm70_fn_prefill", None)
        if ns is not None and hasattr(ns, "gdn_chunk_fwd_fused_sm70"):
            _LOADED = True
            return ns

        try:
            csrc = find_csrc_root()
            src = csrc / "sm70_flashnext" / "flashnext_prefill_sm70.cu"
            if not src.is_file():
                logger.warning_once(
                    "NEUROMANCE sm_70 FlashNext prefill source missing at %s",
                    src,
                )
                _FAILED = True
                return None

            logger.info_once(
                "Loading NEUROMANCE native sm_70 FlashNext prefill extension (%s)",
                _EXT_NAME,
            )
            load_sm70_ext(
                name=_EXT_NAME,
                sources=[src],
                extra_cuda_cflags=[
                    "-O3",
                    "-gencode=arch=compute_70,code=sm_70",
                    "-lineinfo",
                    "--use_fast_math",
                ],
                extra_cflags=["-O3"],
                extra_include_paths=[src.parent, csrc],
                is_python_module=False,
            )
            _LOADED = True
            return getattr(torch.ops, "vllm_sm70_fn_prefill", None)
        except Exception as exc:
            logger.warning_once(
                "Failed to load NEUROMANCE sm_70 FlashNext prefill extension: %s",
                exc,
            )
            _FAILED = True
            return None


def has_sm70_flashnext_ops() -> bool:
    ns = ensure_sm70_flashnext_loaded()
    return ns is not None and hasattr(ns, "gdn_chunk_fwd_fused_sm70")


_D256_EXT_NAME = "_neuromance_sm70_d256_C"
_D256_LOCK = threading.Lock()
_D256_LOADED = False
_D256_FAILED = False


def ensure_sm70_d256_loaded() -> Any | None:
    """Compile (AOT once per ABI) and load `_neuromance_sm70_d256_C`."""
    global _D256_LOADED, _D256_FAILED
    if _D256_LOADED:
        return getattr(torch.ops, "vllm_sm70_d256", None)
    if _D256_FAILED or not is_sm70_flashnext_enabled():
        return None
    if os.environ.get("NEUROMANCE_SM70_D256_PREFILL", "1").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return None

    with _D256_LOCK:
        if _D256_LOADED:
            return getattr(torch.ops, "vllm_sm70_d256", None)
        if _D256_FAILED:
            return None
        ns = getattr(torch.ops, "vllm_sm70_d256", None)
        if ns is not None and hasattr(ns, "causal_prefill_fwd"):
            _D256_LOADED = True
            return ns

        try:
            csrc = find_csrc_root()
            src = csrc / "sm70_flashnext" / "d256_prefill_sm70.cu"
            if not src.is_file():
                _D256_FAILED = True
                return None

            logger.info_once(
                "Loading NEUROMANCE native sm_70 D=256 prefill extension (%s)",
                _D256_EXT_NAME,
            )
            load_sm70_ext(
                name=_D256_EXT_NAME,
                sources=[src],
                extra_cuda_cflags=[
                    "-O3",
                    "-gencode=arch=compute_70,code=sm_70",
                    "-lineinfo",
                    "--use_fast_math",
                ],
                extra_cflags=["-O3"],
                extra_include_paths=[src.parent, csrc],
                is_python_module=False,
            )
            _D256_LOADED = True
            return getattr(torch.ops, "vllm_sm70_d256", None)
        except Exception as exc:
            logger.warning_once(
                "Failed to load NEUROMANCE sm_70 D=256 prefill extension: %s",
                exc,
            )
            _D256_FAILED = True
            return None
