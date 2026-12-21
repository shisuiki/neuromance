# SPDX-License-Identifier: Apache-2.0
"""Volta (`sm_70`) Ring / HC-LL / HCX / Compact-TopK AOT kernel loader."""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.platforms.volta import find_csrc_root, is_volta_gpu, load_sm70_ext

logger = init_logger(__name__)

_EXT_NAME = "_neuromance_sm70_comm_C"
_LOAD_LOCK = threading.Lock()
_LOADED = False


def is_sm70_comm_enabled() -> bool:
    flag = os.environ.get("NEUROMANCE_SM70_COMM", "1").strip().lower()
    if flag in ("0", "false", "no", "off"):
        return False
    return is_volta_gpu()


def ensure_sm70_comm_loaded() -> Any:
    """Compile (AOT once per ABI) and load `_neuromance_sm70_comm_C`."""
    global _LOADED
    if _LOADED and hasattr(torch.ops._C, "sm70_hc_ll_allreduce_combine_norm_out"):
        return torch.ops._C

    with _LOAD_LOCK:
        if _LOADED and hasattr(torch.ops._C, "sm70_hc_ll_allreduce_combine_norm_out"):
            return torch.ops._C

        csrc = find_csrc_root()
        comm_dir = csrc / "sm70_comm"
        sources = [
            comm_dir / "sm70_comm_bindings.cpp",
            comm_dir / "sm70_ring_collectives.cu",
            comm_dir / "sm70_tp4_arn.cu",
            comm_dir / "hc_ll_shard_sm70.cu",
            comm_dir / "exact_row_reduce.cu",
            comm_dir / "compact_half_topk_sm70.cu",
            comm_dir / "hcx_sm70.cu",
        ]
        watch_headers = [
            comm_dir / "hcx_batch_sm70.cuh",
            comm_dir / "gguf_dmv13_core.cuh",
            csrc / "sm70_volta_check.h",
        ]
        logger.info_once(
            "Loading NEUROMANCE native sm_70 Ring/HC-LL/HCX extension (%s)",
            _EXT_NAME,
        )
        load_sm70_ext(
            name=_EXT_NAME,
            sources=sources,
            extra_cuda_cflags=[
                "-O3",
                "-gencode=arch=compute_70,code=sm_70",
                "-lineinfo",
                "--use_fast_math",
            ],
            extra_cflags=["-O3"],
            extra_include_paths=[comm_dir, csrc],
            watch_headers=watch_headers,
            is_python_module=False,
        )
        _LOADED = True
        return torch.ops._C
