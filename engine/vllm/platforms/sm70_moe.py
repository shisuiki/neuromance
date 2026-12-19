# SPDX-License-Identifier: Apache-2.0
"""Volta (`sm_70`) Skinny NVFP4/MXFP4 MoE AOT kernel loader."""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.platforms.volta import find_csrc_root, is_volta_gpu, load_sm70_ext

logger = init_logger(__name__)

_EXT_NAME = "_neuromance_sm70_moe_C"
_LOAD_LOCK = threading.Lock()
_LOADED = False


def is_sm70_moe_enabled() -> bool:
    flag = os.environ.get("NEUROMANCE_SM70_SKINNY_MOE", "1").strip().lower()
    if flag in ("0", "false", "no", "off"):
        return False
    return is_volta_gpu()


def ensure_sm70_moe_loaded() -> Any:
    """Compile (AOT once per ABI) and load `_neuromance_sm70_moe_C`."""
    global _LOADED
    if _LOADED and hasattr(torch.ops._C, "skinny_moe_qpn_sm70"):
        return torch.ops._C

    with _LOAD_LOCK:
        if _LOADED and hasattr(torch.ops._C, "skinny_moe_qpn_sm70"):
            return torch.ops._C

        csrc = find_csrc_root()
        moe_dir = csrc / "sm70_moe"
        sources = [
            moe_dir / "sm70_moe_bindings.cpp",
            moe_dir / "skinny_moe_qpn_sm70.cu",
        ]
        logger.info_once(
            "Loading NEUROMANCE native sm_70 Skinny NVFP4/MXFP4 MoE extension (%s)",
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
            extra_include_paths=[moe_dir, csrc],
            is_python_module=False,
        )
        _LOADED = True
        return torch.ops._C
